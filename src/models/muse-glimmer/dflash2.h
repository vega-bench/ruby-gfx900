// DFlash-2 block drafter for Muse Glimmer 1.5 (dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf: arch dflash with a selector).
//
// One pass of 5 small non-causal layers over [last token, MASK x 15] at positions pos .. pos + 15 drafts up to 15
// tokens. Its context is not tokens but the target's own hidden states: the inputs of target layers 2, 14, 26, 38, 50
// (5 x 6656 floats a position), fused by fc (Q4_K, 33280 -> 6656) + enc.output_norm, then turned into each layer's K / V
// rows of a ring (positions, not tokens: all 5 layers are 2048-wide sliding windows). The block attends to the ring and
// to itself (no causal mask). Each layer wraps attention and FFN in DFlash-2's dynamic grouped 2-tap convolutions; the
// head is the target's lm_head (top 16 a row) re-scored by the low-rank selector (rank 256: predecessor x gate x
// successor), and a greedy walk over that lattice gives the draft. Drafts only: the target verifies every token.
//
// The drafter has no embedding and no lm_head of its own: it borrows the target's through DFlash2Target. Everything
// else (1.75 GiB: 36 Q4_K, 13 BF16 = the conv projections and the selector, 32 F32) lives on one card, so the target can run G9_TSPLIT across both while the
// drafter runs on the home card (its stream). The graph follows llama.cpp's llama_model_dflash (graph_dflash2,
// build_dflash2_conv, build_dflash2_selector) and common_speculative_impl_draft_dflash2::draft (MIT).
//
// Round, for one sequence (ctx):
//   1. ingest(ctx, taps, n, pos0)  the target's tap rows of positions pos0 .. pos0 + n - 1 (prefill chunks; after a
//                                  verification, the rows of the accepted tokens). pos0 < ctx.hi trims first.
//   2. draft(ctx, id_last, pos)    id_last = the token at pos (sampled, not yet run by the target); pos = ctx.hi.
//   3. the target verifies [id_last, d1 .. dk] at pos .. pos + k and accepts a drafts -> ingest the a + 1 rows at pos
//      (or ingest all k + 1 verify rows, then trim(ctx, pos + a + 1)). The block's own K / V never enter the ring,
//      so a rejected draft leaves nothing to undo.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>
#ifndef G9_GL_TREE_HEADER_ONLY
#include <hip/hip_runtime.h>
#include "device.h"
#include "gguf_file.h"
#include "gl_w4.h"
#include "mv.h"
#include "tq1.h"
#endif
#include "glimmer.h"

#if defined(__HIPCC__) || defined(__HIP__)
#define G9_DFL2_HD __host__ __device__ __forceinline__
#else
#define G9_DFL2_HD inline
#endif

namespace g9 {

class Weights;
class Gemm;

namespace dfl2 {

// shapes of the Muse Glimmer 1.5 drafter (checked against the GGUF at load)
constexpr int T = 16;                    // block: the anchor and 15 MASK rows
constexpr int P = T - 1;                 // drafts a block at most
constexpr int E = 6656;                  // hidden
constexpr int F = 19968;                 // FFN
constexpr int NL = 5;                    // layers
constexpr int NH = 32, NKV = 8, HD = 128, GQA = NH / NKV;
constexpr int WIN = 2048;                // sliding window: query q sees key k iff q - k < WIN (llama.cpp's STANDARD swa)
constexpr int KC = 2;                    // conv taps
constexpr int GS = 16;                   // conv group size (channels sharing a dynamic coefficient)
constexpr int NG = E / GS;               // 416 groups
constexpr int NPROJ = 2 * KC * NG;       // 1664: conv_proj rows = [side 0, 1][tap 0, 1][group]
constexpr int RK = 256;                  // selector rank
constexpr int TOP = 16;                  // selector top-k
constexpr int NTAP = 5;                  // target layers tapped
constexpr int TW = NTAP * E;             // 33280 floats a tap row (fc input)
constexpr int CAP = WIN + 1280;          // ring rows a sequence: the window + 1280 positions of rollback room (a rewind of
                                         // up to 1281 tokens leaves the next draft its whole window; 20 KB a row)
constexpr int NSPL = 16;                 // attention key splits
constexpr int ING = 64;                  // ingest rows a chunk at most (the buffers' size; on k_gl_w4 G9_DFL_ING, default 16)
constexpr int NSEG = 16;                 // top-k segments a row (first pass); NSEG * TOP = 256 = second pass's block
constexpr int LAT = TOP + TOP * TOP;     // lattice floats a position: TOP candidate ids, then scores [pred][cand]

// ---- math shared by the kernels and their CPU tests ----

// DFlash-2's dynamic grouped convolution, one output element (build_dflash2_conv, one block of T rows):
//   y[row][i] = sum_{tap < KC} (dyn[row][side][tap][i / GS] + base[side][tap][i]) * x[row - tap][i]   (x[< 0] = 0)
// x [T][E] (row-major), dyn [T][NPROJ] (conv_proj of the conv's input row), base [2][KC][E] (the file's [E, KC, 2])
G9_DFL2_HD float conv_elem(const float * x, const float * dyn, const float * base, int row, int side, int i) {
    const float * d = dyn + (size_t) row * NPROJ + side * KC * NG, * b = base + (size_t) side * KC * E;
    float y = (d[i / GS] + b[i]) * x[(size_t) row * E + i];
    if (row % T) y += (d[NG + i / GS] + b[E + i]) * x[(size_t) (row - 1) * E + i];
    return y;
}

// bf16 bits -> fp32 (exact, as ggml's bf16 to_float)
G9_DFL2_HD float bf16_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
// 32 bf16 weights . x[0..31], summed in j order (the small matvec kernel's per-lane sum)
G9_DFL2_HD float bf16_dot32(const uint16_t * w, const float * x) {
    float s = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (int j = 0; j < 32; ++j) s += bf16_f32(w[j]) * x[j];
    return s;
}
// element e of row tok of a selector table [n_vocab][RK]: BF16 (the file's) or TQ1_0 rows
#ifndef G9_GL_TREE_HEADER_ONLY
G9_DFL2_HD float sel_value(const uint8_t * tab, bool tq1, int tok, int e) {
    return tq1 ? tq1_value(tab + (size_t) tok * TQ1_BYTES, e) : bf16_f32(((const uint16_t *) tab)[(size_t) tok * RK + e]);
}
#endif

// the logit transforms llama.cpp applies before the selector (build_logits): scale, then (pre) softcap
G9_DFL2_HD float logit_xform(float v, float scale, float softcap_pre) {
    if (scale != 0.0f) v *= scale;
    if (softcap_pre > 0.0f) v = tanhf(v / softcap_pre) * softcap_pre;
    return v;
}

// top-k order: larger value first, then smaller id (NaN never wins)
G9_DFL2_HD bool better(float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); }

// keep the TOP best of a stream in v / id (sorted, best first; start with -INFINITY / INT32_MAX). Constant indices only,
// so the arrays stay in registers on the device.
G9_DFL2_HD void topk_push(float * v, int * id, float x, int i) {
    if (!better(x, i, v[TOP - 1], id[TOP - 1])) return;
    v[TOP - 1] = x; id[TOP - 1] = i;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (int j = TOP - 1; j > 0; --j) {
        const bool sw = better(v[j], id[j], v[j - 1], id[j - 1]);
        const float tv = v[j]; const int ti = id[j];
        v[j] = sw ? v[j - 1] : tv;  id[j] = sw ? id[j - 1] : ti;
        v[j - 1] = sw ? tv : v[j - 1]; id[j - 1] = sw ? ti : id[j - 1];
    }
}
G9_DFL2_HD void topk_pop(float * v, int * id) {
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (int j = 0; j < TOP - 1; ++j) { v[j] = v[j + 1]; id[j] = id[j + 1]; }
    v[TOP - 1] = -INFINITY; id[TOP - 1] = 0x7fffffff;
}

// one lattice score: successor(cand) . (predecessor(prev) * gate) + unary(cand), then the optional post softcap
// (build_dflash2_selector). cond = predecessor * gate, already multiplied; rows RK floats; sum in k order
G9_DFL2_HD float lattice_score(const float * cond, const float * succ, float unary, float softcap_post) {
    float s = 0.0f;
    for (int k = 0; k < RK; ++k) s += succ[k] * cond[k];
    s += unary;
    if (softcap_post > 0.0f) s = tanhf(s / softcap_post) * softcap_post;
    return s;
}

// the greedy walk (common_speculative_impl_draft_dflash2::draft, greedy): lat [P][LAT] as the kernel leaves it (ids as
// ints in the first TOP slots, see Lattice), n positions (<= P). out / conf get up to n tokens; stops early when the
// selector's probability of its pick drops below p_min. Returns the drafts written.
struct LatticeRow { int32_t id[TOP]; float s[TOP][TOP]; };   // one position: candidates, scores [predecessor][candidate]
static_assert(sizeof(LatticeRow) == LAT * 4, "lattice row");
inline int walk(const LatticeRow * lat, int n, float p_min, int32_t * out, float * conf) {
    int pred = 0, k = 0;
    for (int i = 0; i < n; ++i) {
        const float * s = lat[i].s[pred];
        int b = 0;
        for (int c = 1; c < TOP; ++c) if (s[c] > s[b]) b = c;   // std::max_element: the first of equal maxima
        float sum = 0.0f;
        for (int c = 0; c < TOP; ++c) sum += std::exp(s[c] - s[b]);
        const float p = 1.0f / sum;
        if (p_min > 0.0f && p < p_min) break;
        pred = b;
        out[k] = lat[i].id[b];
        if (conf) conf[k] = p;
        ++k;
    }
    return k;
}

// Top-K candidates + conditional softmax probabilities for one draft position from DFlash-2's LatticeRow.
struct TreeCand {
    static constexpr int MAX_K = 4;
    int n = 0;
    int32_t tok[MAX_K] = {};
    float prob[MAX_K] = {};
    int8_t lat_idx[MAX_K] = {};   // index 0..TOP-1 in LatticeRow (predecessor index for the next position)
};

inline TreeCand row_topk(const LatticeRow & row, int pred_idx, int K = 3) {
    TreeCand out{};
    K = std::max(1, std::min(K, std::min(TreeCand::MAX_K, TOP)));
    if (pred_idx < 0 || pred_idx >= TOP) pred_idx = 0;
    const float * s = row.s[pred_idx];
    float mx = s[0];
    for (int c = 1; c < TOP; ++c) if (s[c] > mx) mx = s[c];
    float p[TOP], sum = 0.0f;
    for (int c = 0; c < TOP; ++c) { p[c] = std::exp(s[c] - mx); sum += p[c]; }
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    bool used[TOP] = {};
    for (int k = 0; k < K; ++k) {
        int b = -1;
        for (int c = 0; c < TOP; ++c)
            if (!used[c] && (b < 0 || s[c] > s[b])) b = c;
        if (b < 0) break;
        used[b] = true;
        out.tok[out.n] = row.id[b];
        out.prob[out.n] = p[b] * inv;
        out.lat_idx[out.n] = (int8_t) b;
        ++out.n;
    }
    return out;
}

// Extract top-K candidates + probabilities along the greedy spine of lat[0..n_lat-1] (zero extra forward pass).
inline int extract_tree_candidates(const LatticeRow * lat, int n_lat, TreeCand * out, int K = 3) {
    if (!lat || !out || n_lat <= 0) return 0;
    int pred = 0;
    for (int i = 0; i < n_lat; ++i) {
        out[i] = row_topk(lat[i], pred, K);
        if (out[i].n <= 0) return i;
        pred = out[i].lat_idx[0];
    }
    return n_lat;
}

struct TreeBuildOpts {
    int max_nodes = 12;                  // 1 .. 16 (including root node 0)
    int max_depth = P;                   // cap on tree depth (<= min(n_lat, room))
    int top_k = 3;                       // max children expanded per lattice node (1 .. 4)
    float cal = 1.0f;                    // confidence calibration multiplier
    float p_min = 0.0f;                  // optional minimum cumulative probability threshold
    const int32_t * lk_toks = nullptr;   // optional LookupIndex / NgramStack branch (G9_GL_HYBRID_TREE=1)
    int lk_n = 0;
    int lk_max_nodes = 6;                // max new nodes reserved for hybrid lookup branch when it disagrees
};

struct TreeBuildResult {
    int n_nodes = 0;
    int lk_added = 0;                    // new nodes injected from hybrid lookup branch
    float expected_acc = 0.0f;           // sum_{u > 0} cum_p[u] (expected accepted drafts under DFlash-2 model)
    float node_prob[GlTreeSpec::MAX_NODES] = {};
};

// Build a greedy expected-acceptance optimal sparse token tree from DFlash-2's conditioned LatticeRow[n_lat],
// optionally merging a secondary LookupIndex/NgramStack branch whenever it disagrees with DFlash-2.
inline TreeBuildResult build_lattice_tree(const LatticeRow * lat, int n_lat, int32_t root_tok,
                                          const TreeBuildOpts & opt, GlTreeSpec & tree) {
    TreeBuildResult res{};
    tree.init_root(root_tok);
    res.node_prob[0] = 1.0f;
    const int max_n = std::max(1, std::min(opt.max_nodes, GlTreeSpec::MAX_NODES));
    const int max_d_all = std::max(0, std::min(opt.max_depth, GlTreeSpec::MAX_NODES - 1));
    const int max_d_lat = lat && n_lat > 0 ? std::min(max_d_all, n_lat) : 0;
    const int K = std::max(1, std::min(opt.top_k, TreeCand::MAX_K));
    const float cal = std::max(0.1f, std::min(2.0f, opt.cal));

    struct FItem { int parent; int32_t tok; float cum_p; int8_t lat_idx; int8_t depth; };
    std::vector<FItem> front;
    front.reserve(64);
    auto push_children = [&](int parent_node, int parent_depth, int pred_lat_idx, float parent_p) {
        if (!lat || parent_depth >= max_d_lat) return;
        const TreeCand tc = row_topk(lat[parent_depth], pred_lat_idx, K);
        for (int c = 0; c < tc.n; ++c) {
            if (tc.tok[c] < 0) continue;
            const float cp = parent_p * std::min(1.0f, tc.prob[c] * cal);
            front.push_back(FItem{parent_node, tc.tok[c], cp, tc.lat_idx[c], (int8_t) (parent_depth + 1)});
        }
    };
    auto expand_to = [&](int target_n) {
        while (tree.n_nodes < target_n && !front.empty()) {
            int bi = 0;
            for (int i = 1; i < (int) front.size(); ++i) {
                const FItem & a = front[i], & b = front[bi];
                if (a.cum_p > b.cum_p ||
                    (a.cum_p == b.cum_p && (a.depth < b.depth ||
                    (a.depth == b.depth && (a.parent < b.parent ||
                    (a.parent == b.parent && a.tok < b.tok)))))) bi = i;
            }
            const FItem best = front[bi];
            front[bi] = front.back();
            front.pop_back();
            if (opt.p_min > 0.0f && best.cum_p < opt.p_min && tree.n_nodes > 1) break;
            if (tree.find_child(best.parent, best.tok) >= 0) continue;
            const int u = tree.add_node(best.tok, best.parent);
            if (u < 0) continue;
            res.node_prob[u] = best.cum_p;
            res.expected_acc += best.cum_p;
            push_children(u, best.depth, best.lat_idx, best.cum_p);
        }
    };

    if (max_d_lat > 0) push_children(0, 0, 0, 1.0f);

    int lk_use = 0;
    if (opt.lk_toks && opt.lk_n > 0) {
        while (lk_use < opt.lk_n && lk_use < max_d_all && opt.lk_toks[lk_use] >= 0) ++lk_use;
    }

    if (lk_use > 0 && max_n > 1) {
        if (max_d_lat > 0) {
            const int lk_cap = max_n <= 2 ? 1 : std::max(0, std::min(opt.lk_max_nodes, max_n - 2));
            const int lk_res = std::min(lk_use, lk_cap);
            // Phase 1: expand DFlash-2 optimal tree leaving room for the hybrid lookup branch
            expand_to(max_n - lk_res);
            // Phase 2: inject lookup branch (reuses any matching prefix/sibling nodes without duplication)
            res.lk_added = gl_tree_merge_branch(tree, opt.lk_toks, lk_use, max_n, lk_res);
            // Phase 3: fill any leftover slots (when lookup shared prefix nodes) with next-best DFlash-2 frontier nodes
            expand_to(max_n);
        } else {
            res.lk_added = gl_tree_merge_branch(tree, opt.lk_toks, lk_use, max_n, max_n - 1);
        }
    } else {
        expand_to(max_n);
    }

    tree.finalize();
    res.n_nodes = tree.n_nodes;
    return res;
}

// ---- Wave 24 Track E: PEARL speculative pre-drafting controller (G9_DFL_PEARL=1, opt-in default 0) ----
// Adaptive gating + hysteresis + miss-streak exponential cooldown so high-acceptance regimes (code/edits/reasoning)
// overlap DFlash-2's 12.7 ms pass with target lm_head + sampling + commit (~0 ms draft latency on PEARL hit),
// while low-acceptance chat pays ZERO wasted pre-drafts and every miss rolls back 100% bit-exact losslessly.
struct PearlController {
    enum class State : uint8_t { Idle = 0, IngestArmed = 1, PreDrafting = 2, HitReady = 3 };
    enum class Outcome : uint8_t { None = 0, Hit = 1, IngestHitOnly = 2, FullMiss = 3 };

    static constexpr float DEFAULT_THRESH = 0.70f;
    static constexpr float MIN_THRESH = 0.05f;
    static constexpr float MAX_THRESH = 1.00f;
    static constexpr float HYST_BAND = 0.10f;
    static constexpr float EMA_ALPHA = 0.20f;
    static constexpr int MAX_MISS_STREAK = 3;
    static constexpr int MAX_COOLDOWN = 16;

    // Config
    bool on = false;
    bool async_feed = false;
    float thresh = DEFAULT_THRESH;
    float hyst_off = HYST_BAND;
    float ema_alpha = EMA_ALPHA;
    int max_miss_streak = MAX_MISS_STREAK;
    int max_cooldown = MAX_COOLDOWN;

    // Runtime state
    State state = State::Idle;
    float acc_ema = 0.0f;
    bool acc_init = false;
    bool last_full_accept = false;
    bool gate_open = false;
    int miss_streak = 0;
    int cooldown = 0;
    int cooldown_step = 0;

    // Active speculation cycle metadata
    int pred_pos0 = 0;
    int pred_depth = 0;
    int32_t pred_next = -1;
    int pred_ask = 0;
    bool pred_has_draft = false;

    // Telemetry
    long pearl_attempts = 0;
    long pearl_hits = 0;
    long pearl_ingest_hits = 0;
    long pearl_misses = 0;
    long pearl_skipped_cool = 0;
    long pearl_skipped_low_acc = 0;
    double saved_ms = 0.0;

    static bool parse_enabled(const char * v) { return v && *v && std::atoi(v) != 0; }
    static bool env_enabled() { return parse_enabled(std::getenv("G9_DFL_PEARL")); }

    static bool parse_async_feed(const char * v, bool pearl_on) {
        if (pearl_on) return true;
        return v && *v && std::atoi(v) != 0;
    }
    static bool env_async_feed(bool pearl_on) { return parse_async_feed(std::getenv("G9_DFL_ASYNC_FEED"), pearl_on); }

    static float parse_thresh(const char * v) {
        if (!v || !*v) return DEFAULT_THRESH;
        char * end = nullptr;
        const float f = std::strtof(v, &end);
        if (!end || end == v || *end != '\0' || !std::isfinite(f)) return DEFAULT_THRESH;
        return std::max(MIN_THRESH, std::min(MAX_THRESH, f));
    }
    static float env_thresh() { return parse_thresh(std::getenv("G9_DFL_PEARL_THRESH")); }

    void init_from_env() {
        on = env_enabled();
        async_feed = env_async_feed(on);
        thresh = env_thresh();
        reset_reply();
    }

    void reset_reply() {
        state = State::Idle;
        acc_ema = 0.0f;
        acc_init = false;
        last_full_accept = false;
        gate_open = false;
        miss_streak = 0;
        cooldown = 0;
        cooldown_step = 0;
        pred_pos0 = 0;
        pred_depth = 0;
        pred_next = -1;
        pred_ask = 0;
        pred_has_draft = false;
        pearl_attempts = 0;
        pearl_hits = 0;
        pearl_ingest_hits = 0;
        pearl_misses = 0;
        pearl_skipped_cool = 0;
        pearl_skipped_low_acc = 0;
        saved_ms = 0.0;
    }

    double hit_rate() const {
        return pearl_attempts > 0 ? (double) pearl_hits / (double) pearl_attempts : 0.0;
    }

    // Observe target verification acceptance (called every DFlash-2 verify cycle).
    void observe_verify(int nd, int accepted, bool full_depth) {
        if (nd <= 0) return;
        const float ratio = std::max(0.0f, std::min(1.0f, (float) accepted / (float) nd));
        if (!acc_init) { acc_ema = ratio; acc_init = true; }
        else           { acc_ema += (ratio - acc_ema) * ema_alpha; }
        last_full_accept = full_depth;
        if (!gate_open) {
            if (acc_ema >= thresh || last_full_accept) gate_open = true;
        } else {
            const float low = std::max(MIN_THRESH, thresh - hyst_off);
            if (acc_ema < low && !last_full_accept) gate_open = false;
        }
    }

    // Decide whether to launch a speculative pre-draft for this cycle (consumes 1 cooldown step if cooling down).
    bool should_pre_draft(bool has_pred_next, float pred_branch_prob = 1.0f) {
        if (!on || !has_pred_next) return false;
        if (cooldown > 0) {
            --cooldown;
            ++pearl_skipped_cool;
            return false;
        }
        if (!gate_open && !last_full_accept) {
            ++pearl_skipped_low_acc;
            return false;
        }
        if (pred_branch_prob < 0.15f && !last_full_accept) {
            ++pearl_skipped_low_acc;
            return false;
        }
        return true;
    }

    void begin_cycle(int pos0, int pred_depth_in, int32_t pred_next_in, bool with_pre_draft, int ask) {
        pred_pos0 = pos0;
        pred_depth = std::max(0, pred_depth_in);
        pred_next = pred_next_in;
        pred_ask = ask;
        pred_has_draft = with_pre_draft;
        state = with_pre_draft ? State::PreDrafting : State::IngestArmed;
        if (with_pre_draft) ++pearl_attempts;
    }

    // Resolve the speculative cycle once target verification returns (path_contiguous, accepted, actual_next).
    Outcome resolve_verify(bool path_contiguous, int accepted, int32_t actual_next, bool can_use_next, double est_draft_ms) {
        if (state == State::Idle) return Outcome::None;
        const bool was_predraft = (state == State::PreDrafting);
        const bool is_hit = was_predraft && path_contiguous && (accepted == pred_depth) && (actual_next == pred_next) && can_use_next;
        if (is_hit) {
            ++pearl_hits;
            ++pearl_ingest_hits;
            saved_ms += std::max(0.0, est_draft_ms);
            miss_streak = 0;
            cooldown = 0;
            cooldown_step = 0;
            state = State::HitReady;
            return Outcome::Hit;
        }
        if (was_predraft) {
            ++pearl_misses;
            ++miss_streak;
            if (miss_streak >= max_miss_streak) {
                cooldown_step = std::min(cooldown_step + 1, 4);
                cooldown = std::min(max_cooldown, 1 << cooldown_step);
                miss_streak = 0;
            }
        }
        const bool ing_ok = path_contiguous && accepted >= 0 && (1 + accepted) <= (1 + pred_depth);
        state = State::Idle;
        pred_has_draft = false;
        if (ing_ok) {
            ++pearl_ingest_hits;
            return Outcome::IngestHitOnly;
        }
        return Outcome::FullMiss;
    }

    void consume_hit() {
        if (state == State::HitReady) {
            state = State::Idle;
            pred_has_draft = false;
        }
    }

    void discard() {
        state = State::Idle;
        pred_has_draft = false;
    }
};

// Predict the contiguous winning branch and its next bonus token from the finished DFlash-2 lattice.
// Returns pred_depth (number of drafts in contiguous prefix 0..pred_depth); sets pred_next (-1 if unavailable) and pred_prob.
inline int predict_pearl_continuation(const LatticeRow * lat, int n_lat, const GlTreeSpec * tree,
                                      int nd_linear, const int32_t * linear_d, float cal,
                                      int32_t & pred_next, float & pred_prob) {
    pred_next = -1;
    pred_prob = 0.0f;
    cal = std::max(0.1f, std::min(2.0f, cal));
    if (!lat || n_lat <= 0) return tree ? std::max(0, tree->n_nodes - 1) : std::max(0, nd_linear);

    int pred_idx = 0;
    float cum_p = 1.0f;
    if (tree && tree->n_nodes > 1) {
        // Walk the contiguous prefix 0 -> 1 -> 2 -> ... -> D where parent[d] == d - 1.
        int u = 0;
        while (u + 1 < tree->n_nodes && tree->parent[u + 1] == u && u < n_lat) {
            const int32_t want_tok = tree->tok[u + 1];
            const TreeCand tc = row_topk(lat[u], pred_idx, TreeCand::MAX_K);
            int found = -1;
            for (int c = 0; c < tc.n; ++c) {
                if (tc.tok[c] == want_tok) { found = c; break; }
            }
            if (found < 0) {
                // Token came from hybrid lookup branch or outside top-4: still contiguous in tap_buffer, stop lattice prob trace.
                cum_p *= 0.5f;
                pred_idx = 0;
            } else {
                cum_p *= std::min(1.0f, tc.prob[found] * cal);
                pred_idx = tc.lat_idx[found];
            }
            ++u;
        }
        if (u < n_lat) {
            const TreeCand nxt = row_topk(lat[u], pred_idx, 1);
            // Only propose nxt.tok[0] as a PEARL exit bonus token if it is NOT already a child of u in the tree!
            if (nxt.n > 0 && nxt.tok[0] >= 0 && tree->find_child(u, nxt.tok[0]) < 0) {
                pred_next = nxt.tok[0];
                pred_prob = cum_p * std::min(1.0f, nxt.prob[0] * cal);
            }
        }
        return u;
    }

    // Linear chain of nd_linear drafts: all 0..nd_linear are contiguous in tap_buffer.
    const int d_len = std::max(0, nd_linear);
    for (int k = 0; k < d_len && k < n_lat; ++k) {
        const TreeCand tc = row_topk(lat[k], pred_idx, TreeCand::MAX_K);
        int found = -1;
        if (linear_d) {
            for (int c = 0; c < tc.n; ++c) if (tc.tok[c] == linear_d[k]) { found = c; break; }
        }
        if (found >= 0) {
            cum_p *= std::min(1.0f, tc.prob[found] * cal);
            pred_idx = tc.lat_idx[found];
        } else if (tc.n > 0) {
            cum_p *= 0.5f;
            pred_idx = tc.lat_idx[0];
        }
    }
    if (d_len < n_lat) {
        const TreeCand nxt = row_topk(lat[d_len], pred_idx, 1);
        if (nxt.n > 0 && nxt.tok[0] >= 0) {
            pred_next = nxt.tok[0];
            pred_prob = cum_p * std::min(1.0f, nxt.prob[0] * cal);
        }
    }
    return d_len;
}

// mmqk_pk items for a product of nt rows (1 .. ING): ceil(nt / 16) int pairs (rows << 16 | matrix 0, first row), 16 rows
// an item, the last rounded up to 8 (the kernel's step: up to 7 pad rows read and written). Returns the items.
inline int pk_items(int nt, int * it) {
    int n = 0;
    for (int r0 = 0; r0 < nt; r0 += 16, ++n) {
        it[2 * n] = ((std::min(16, nt - r0) + 7) / 8 * 8) << 16;
        it[2 * n + 1] = r0;
    }
    return n;
}
// k_smv's split of nb 256-weight blocks (a matrix of N rows, 32 rows a workgroup): slices of nbk blocks, about 256
// workgroups in all (want > 0: at most want slices; 1: none). Returns the slices; nbk the blocks of each but the last.
inline int smv_split(int64_t N, int nb, int want, int & nbk) {
    const int rb = (int) std::max<int64_t>(1, N / 32);
    if (want <= 0) want = std::max(1, (256 + rb - 1) / rb);
    want = std::max(1, std::min(want, nb));
    nbk = (nb + want - 1) / want;
    return (nb + nbk - 1) / nbk;
}

// ---- Wave 26 Track E: Single-16 GiB MI25 DFlash-2 Host Offload & Async Ping-Pong Prefetch (host-only safe) ----
// Env vars:
//   G9_DFL_HOST=0|1|auto               (default: auto -> 100% VRAM when free_vram >= all_vram + 256 MiB; progressive offload otherwise)
//   G9_DFL_HOST_LAYERS=N|auto          (default: auto -> 0..5 trailing layers' Q4_K weights in zero-copy mapped pinned host RAM)
//   G9_DFL_HOST_PREFETCH=0|1|auto      (default: auto -> 1 on gfx900 when host_layers > 0 and >=1 HBM2 staging slot fits, else 0)
//   G9_DFL_HOST_PREFETCH_SLOTS=1|2|auto (default: auto -> up to min(2, host_layers) HBM2 staging slots)
enum class HostMode : uint8_t { Off = 0, On = 1, Auto = 2 };

struct HostSpec {
    HostMode mode = HostMode::Auto;
    int explicit_layers = -1;                  // -1 = auto, 0..NL = explicit trailing layer count
    HostMode prefetch_mode = HostMode::Auto;
    int req_prefetch_slots = 0;                // 0 = auto (up to 2), 1 or 2
    bool host_was_set = false;
    bool layers_was_set = false;
};

inline HostMode parse_host_mode(const char * v) {
    if (!v || !*v || std::strcmp(v, "auto") == 0) return HostMode::Auto;
    if (std::strcmp(v, "0") == 0) return HostMode::Off;
    if (std::strcmp(v, "1") == 0) return HostMode::On;
    throw std::runtime_error(std::string("G9_DFL_HOST=") + v + ": expected 0, 1, or \"auto\"");
}

inline int parse_host_layers(const char * v) {
    if (!v || !*v || std::strcmp(v, "auto") == 0) return -1;
    char * end = nullptr;
    const bool digit0 = v[0] >= '0' && v[0] <= '9';
    const long val = digit0 ? std::strtol(v, &end, 10) : -1;
    if (!digit0 || !end || *end != '\0' || end == v || val < 0 || val > NL)
        throw std::runtime_error(std::string("G9_DFL_HOST_LAYERS=") + v + ": expected 0.." + std::to_string(NL) + " or \"auto\"");
    return (int) val;
}

inline HostMode parse_host_prefetch(const char * v) {
    if (!v || !*v || std::strcmp(v, "auto") == 0) return HostMode::Auto;
    if (std::strcmp(v, "0") == 0) return HostMode::Off;
    if (std::strcmp(v, "1") == 0) return HostMode::On;
    throw std::runtime_error(std::string("G9_DFL_HOST_PREFETCH=") + v + ": expected 0, 1, or \"auto\"");
}

inline int parse_host_prefetch_slots(const char * v) {
    if (!v || !*v || std::strcmp(v, "auto") == 0 || std::strcmp(v, "0") == 0) return 0;
    if (std::strcmp(v, "1") == 0) return 1;
    if (std::strcmp(v, "2") == 0) return 2;
    throw std::runtime_error(std::string("G9_DFL_HOST_PREFETCH_SLOTS=") + v + ": expected 1, 2, or \"auto\"");
}

inline HostSpec env_host_spec() {
    HostSpec s{};
    const char * eh = std::getenv("G9_DFL_HOST");
    const char * el = std::getenv("G9_DFL_HOST_LAYERS");
    s.host_was_set = eh && *eh;
    s.layers_was_set = el && *el;
    s.mode = parse_host_mode(eh);
    s.explicit_layers = parse_host_layers(el);
    s.prefetch_mode = parse_host_prefetch(std::getenv("G9_DFL_HOST_PREFETCH"));
    s.req_prefetch_slots = parse_host_prefetch_slots(std::getenv("G9_DFL_HOST_PREFETCH_SLOTS"));
    return s;
}

struct HostVramInput {
    size_t fixed_bytes = 0;                       // norms + cbase + selector_hidden + scratch_bytes + 1 ctx ring
    size_t fc_bytes = 0;                          // fc.weight Q4_K bytes (~119 MiB on 1 card)
    size_t sel_bytes = 0;                         // selector_predecessor + selector_successor (~197 MiB on card 0)
    size_t conv_bytes = 0;                        // 10 layer conv_proj matrices (~211 MiB on 1 card)
    size_t layer_bytes[NL] = {};                  // per-layer 7 Q4_K matrices (~250.5 MiB/layer on 1 card)
    size_t free_vram = 0;                         // free VRAM before DFlash-2 allocs (0 = unknown/unlimited)
    size_t vram_headroom = (size_t) 256 << 20;    // auto trigger & safety reserve (default 256 MiB)
    size_t prefetch_headroom = (size_t) 64 << 20; // minimum reserve left after prefetch staging slots
#ifdef G9_GFX900
    bool prefetch_auto_default = true;
#else
    bool prefetch_auto_default = false;
#endif
};

struct HostPlan {
    bool active = false;
    bool host_fc = false;
    bool host_sel = false;
    bool host_conv = false;
    int host_layers = 0;
    int first_host = NL;
    bool prefetch_wanted = false;
    bool prefetch_active = false;
    bool prefetch_fallback_oom = false;
    int prefetch_slots = 0;
    size_t prefetch_slot_bytes = 0;
    size_t prefetch_vram_bytes = 0;
    size_t vram_weights_bytes = 0;
    size_t host_weights_bytes = 0;
    size_t est_total_vram_bytes = 0;

    int slot_for(int l) const {
        return (prefetch_active && prefetch_slots > 0 && l >= first_host && l < NL) ? ((l - first_host) % prefetch_slots) : -1;
    }
    int next_after(int l) const {
        if (!prefetch_active || l < first_host) return -1;
        const int nx = l + prefetch_slots;
        return nx < NL ? nx : -1;
    }
};

// Plan HBM2 staging slot count for already-chosen host_layers against available free VRAM (leaving reserve_bytes untouched).
inline void plan_host_prefetch_slots(HostPlan & p, const HostSpec & spec, size_t max_layer_bytes,
                                     size_t free_vram, size_t reserve_bytes, bool auto_default) {
    p.prefetch_wanted = false;
    p.prefetch_active = false;
    p.prefetch_fallback_oom = false;
    p.prefetch_slots = 0;
    p.prefetch_slot_bytes = 0;
    p.prefetch_vram_bytes = 0;
    if (p.host_layers <= 0 || max_layer_bytes == 0) return;
    p.prefetch_wanted = (spec.prefetch_mode == HostMode::On) ||
                        (spec.prefetch_mode == HostMode::Auto && auto_default);
    if (!p.prefetch_wanted) return;
    p.prefetch_slot_bytes = max_layer_bytes;
    const size_t usable = free_vram > reserve_bytes ? (free_vram - reserve_bytes) : 0;
    const int max_by_vram = (int) std::min<size_t>(2, usable / max_layer_bytes);
    const int want = spec.req_prefetch_slots > 0 ? std::min(spec.req_prefetch_slots, p.host_layers)
                                                 : std::min(2, p.host_layers);
    const int granted = std::min(want, max_by_vram);
    if (granted <= 0) {
        p.prefetch_fallback_oom = true;
        return;
    }
    p.prefetch_active = true;
    p.prefetch_slots = granted;
    p.prefetch_vram_bytes = (size_t) granted * max_layer_bytes;
}

inline HostPlan plan_host_offload(const HostSpec & spec, const HostVramInput & in) {
    HostPlan p{};
    size_t layers_sum = 0;
    for (int l = 0; l < NL; ++l) layers_sum += in.layer_bytes[l];
    const size_t all_weights = in.fc_bytes + in.sel_bytes + in.conv_bytes + layers_sum;
    const size_t all_vram = in.fixed_bytes + all_weights;

    auto finalize = [&] {
        p.first_host = NL - p.host_layers;
        p.host_weights_bytes = (p.host_fc ? in.fc_bytes : 0) + (p.host_sel ? in.sel_bytes : 0) + (p.host_conv ? in.conv_bytes : 0);
        size_t max_lb = 0;
        for (int l = p.first_host; l < NL; ++l) {
            p.host_weights_bytes += in.layer_bytes[l];
            if (in.layer_bytes[l] > max_lb) max_lb = in.layer_bytes[l];
        }
        p.vram_weights_bytes = all_weights - p.host_weights_bytes;
        p.active = p.host_fc || p.host_sel || p.host_conv || p.host_layers > 0;
        const size_t base_vram = in.fixed_bytes + p.vram_weights_bytes;
        const size_t rem_vram = (in.free_vram == 0)
            ? ((size_t) 4 << 30)
            : (in.free_vram > base_vram ? (in.free_vram - base_vram) : 0);
        plan_host_prefetch_slots(p, spec, max_lb, rem_vram, in.prefetch_headroom, in.prefetch_auto_default);
        p.est_total_vram_bytes = base_vram + p.prefetch_vram_bytes;
    };

    if (spec.mode == HostMode::Off) {
        finalize();
        return p;
    }

    const size_t budget = in.free_vram > in.vram_headroom ? (in.free_vram - in.vram_headroom) : 0;

    if (spec.mode == HostMode::Auto && spec.explicit_layers < 0) {
        // Ample VRAM (e.g. 2x MI25): keep 100% of DFlash-2 in VRAM with zero overhead.
        if (in.free_vram == 0 || all_vram <= budget) {
            finalize();
            return p;
        }
        size_t need = all_vram;
        // Stage 1: selector tables (~197 MiB, k_lattice reads < 256 KiB/draft -> ~0 ms penalty)
        if (need > budget && in.sel_bytes > 0) { p.host_sel = true; need -= in.sel_bytes; }
        // Stage 2: fc.weight (~119 MiB, ingest-only -> 0 ms draft penalty)
        if (need > budget && in.fc_bytes > 0) { p.host_fc = true; need -= in.fc_bytes; }
        // Stage 3: trailing layers' Q4_K weights (~250.5 MiB/layer)
        for (int l = NL - 1; l >= 0 && need > budget; --l) {
            ++p.host_layers;
            need -= in.layer_bytes[l];
        }
        // Stage 4: conv_proj small matrices (~211 MiB) when VRAM is ultra-tight (< ~400 MiB free)
        if (need > budget && in.conv_bytes > 0) { p.host_conv = true; need -= in.conv_bytes; }
        finalize();
        return p;
    }

    if (spec.mode == HostMode::Auto && spec.explicit_layers >= 0) {
        p.host_layers = std::max(0, std::min(NL, spec.explicit_layers));
        if (in.free_vram > 0) {
            size_t need = all_vram;
            for (int l = NL - p.host_layers; l < NL; ++l) need -= in.layer_bytes[l];
            if (need > budget && in.sel_bytes > 0) { p.host_sel = true; need -= in.sel_bytes; }
            if (need > budget && in.fc_bytes > 0)  { p.host_fc = true; need -= in.fc_bytes; }
            if (need > budget && in.conv_bytes > 0) { p.host_conv = true; need -= in.conv_bytes; }
        }
        finalize();
        return p;
    }

    // Forced G9_DFL_HOST=1
    p.host_fc = (in.fc_bytes > 0);
    p.host_sel = (in.sel_bytes > 0);
    p.host_layers = spec.explicit_layers >= 0 ? std::max(0, std::min(NL, spec.explicit_layers)) : NL;
    if (in.free_vram > 0) {
        size_t need = all_vram - (p.host_fc ? in.fc_bytes : 0) - (p.host_sel ? in.sel_bytes : 0);
        for (int l = NL - p.host_layers; l < NL; ++l) need -= in.layer_bytes[l];
        if (need > budget && in.conv_bytes > 0) p.host_conv = true;
    }
    finalize();
    return p;
}

// Classify a DFlash-2 Q4_K tensor: returns layer index 0..NL-1 (with kind 0..6), -2 for fc.weight, -1 otherwise.
inline int q4k_tensor_layer(const std::string & name, int & kind) {
    kind = -1;
    if (name == "fc.weight") return -2;
    if (name.rfind("blk.", 0) != 0) return -1;
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos || dot == 4) return -1;
    int l = 0;
    for (size_t i = 4; i < dot; ++i) {
        if (name[i] < '0' || name[i] > '9') return -1;
        l = l * 10 + (name[i] - '0');
    }
    if (l < 0 || l >= NL) return -1;
    const std::string suf = name.substr(dot + 1);
    if (suf == "attn_q.weight") kind = 0;
    else if (suf == "attn_k.weight") kind = 1;
    else if (suf == "attn_v.weight") kind = 2;
    else if (suf == "attn_output.weight") kind = 3;
    else if (suf == "ffn_gate.weight") kind = 4;
    else if (suf == "ffn_up.weight") kind = 5;
    else if (suf == "ffn_down.weight") kind = 6;
    else return -1;
    return l;
}

} // namespace dfl2
} // namespace g9

#ifndef G9_GL_TREE_HEADER_ONLY
namespace g9 {
// ---- the model's metadata, its tensor manifest and the host-side repack (no GPU needed) ----

struct DFlash2Spec {
    int n_layer = 0, n_embd = 0, n_ff = 0, n_head = 0, n_head_kv = 0, head_dim = 0, block_size = 0;
    int conv_kernel = 0, conv_group = 0, sel_rank = 0, sel_top_k = 0, swa = 0, mask_token = -1;
    bool causal = true, softcap_post = false;
    float eps = 0, rope_base = 0, logit_scale = 0, softcap = 0;   // logit_scale / softcap: the drafter file's (0: none)
    int taps[dfl2::NTAP] = {};
    int64_t n_vocab = 0;                                          // selector rows (the target's vocabulary)
    // reads and checks every key against the compiled shapes; throws std::runtime_error naming the first mismatch
    static DFlash2Spec read(const GGUFFile & f);
};

// every tensor the file must hold (81): name, shape, type(s), and how the drafter stores it. The small matrices (conv
// projections, selector_hidden) and the selector tables are BF16 in the published file; TQ1_0 is taken too (TQ1R repack).
enum class Dfl2Role { MatQ4K, Small, SelRows, Vec, ConvBase };
struct Dfl2Expect { std::string name; int64_t ne[3]; ggml_type type; ggml_type alt; Dfl2Role role; };   // alt: GGML_TYPE_COUNT = none
const std::vector<Dfl2Expect> & dflash2_expected();

struct Dfl2Manifest {
    std::vector<std::string> matched, missing, unexpected, bad;   // bad: present with another shape / type ("name: why")
    std::map<std::string, int> type_counts;                       // file tensors by type name
    size_t bytes = 0;                                             // tensor data in the file
    bool ok() const { return missing.empty() && unexpected.empty() && bad.empty() && matched.size() == dflash2_expected().size(); }
};
Dfl2Manifest dflash2_manifest(const GGUFFile & f);

// the drafter's host image: the small matrices (BF16 rows as they are, or TQ1_0 repacked to TQ1R), the selector tables
// (raw rows), conv bases; the Q4_K matrices and norm vectors go through Weights::load at upload
struct Dfl2Small {
    ggml_type type = GGML_TYPE_COUNT;         // BF16 or TQ1_0
    int64_t K = 0, N = 0;
    std::vector<uint16_t> bf;                 // BF16: [N][K]
    std::vector<uint32_t> codes;              // TQ1_0: TQ1R codes [N][K / 256][16]
    std::vector<float> d;                     //        and scales [N][K / 256]
    size_t bytes() const { return bf.size() * 2 + codes.size() * 4 + d.size() * 4; }
};
// raw TQ1_0 / BF16 rows of [K][N] (the file's bytes) -> a Dfl2Small
Dfl2Small dflash2_small(ggml_type t, const uint8_t * src, int64_t K, int64_t N);
struct DFlash2Host {
    std::map<std::string, Dfl2Small> small;   // blk.L.{attn,ffn}_conv_proj.weight, selector_hidden.weight
    ggml_type sel_type = GGML_TYPE_COUNT;     // the selector tables' rows: BF16 (RK * 2 bytes) or TQ1_0 (one 54-byte block)
    std::vector<uint8_t> sel_pred, sel_succ;  // raw rows [n_vocab]
    std::vector<float> conv_base;             // [NL][attn, ffn][side][tap][E]
    static DFlash2Host build(const GGUFFile & f, const DFlash2Spec & s);
};

// ---- the target's half of the deal ----

// optional two-card tensor split hooks (from Glimmer's GlTsGroup when G9_TSPLIT is active)
struct DflTsSlot {
    void * mine = nullptr;
    const void * other = nullptr;
    int * f_mine = nullptr;
    const int * f_other = nullptr;
    int * err = nullptr;
    unsigned long long limit = 0;
    int seq = 0;
};

struct DFlash2Peer {
    int dev0 = 0, dev1 = -1;
    hipStream_t st1 = nullptr;
    bool lm_split = false;
    int64_t v_loc0 = 0, v_loc1 = 0, v_off1 = 0;
    std::function<void(int rank, float * x, size_t n, hipStream_t st)> ts_sum;
    std::function<DflTsSlot(int rank)> ts_next_slot;
    std::function<void(const std::function<void()> &, const std::function<void()> &)> ts_exec;
    std::function<void(int rank, const float * h, const void * hq8, int rows, float * logits, int64_t ld, hipStream_t st)> lm_head_local;
    std::function<void(int rank, const uint32_t * ylg, int rows, float * logits, int64_t ld, hipStream_t st)> lm_head_local_y;
    std::function<const float *(int rank)> tap_buffer_rank;
};

struct DFlash2Target {
    // the target's token_embd row of token id (E floats, unscaled), on the host
    std::function<void(int32_t id, float * row)> embed;
    // logits[r][v] = output.weight . h[r] for r < rows (<= P), v < n_vocab, raw (before logit scale / softcap); h: the
    // drafter's output_norm rows (fp32, E floats apart), hq8: the same rows as q8_1 (E / 32 blocks apart). Queue it on
    // st (the drafter's stream) or order it after / before it. logits ld floats apart, on the drafter's card.
    std::function<void(const float * h, const void * hq8, int rows, float * logits, int64_t ld, hipStream_t st)> lm_head;
    DFlash2Peer peer;

    // the usual ones: embed rows from the target's mmapped GGUF (embed_row); lm_head = one DevMat on the drafter's card
    static std::function<void(int32_t, float *)> embed_from(const GGUFFile & f, const TensorInfo & token_embd);
    static std::function<void(const float *, const void *, int, float *, int64_t, hipStream_t)> lm_head_from(const DevMat & output);
};

// a sequence's context: K / V of positions [lo, hi) in a ring, position p at row p % CAP
struct DFlash2Ctx {
    DevBuf ring;                           // f16 [NL][nkv][K, V][CAP][HD] on rank 0
    DevBuf ring1;                          // rank 1's half of the ring under tensor split (empty on single card)
    int lo = 0, hi = 0;
    int lo1 = 0, hi1 = 0;
    void reset() { lo = hi = lo1 = hi1 = 0; }
    int n_past() const { return hi; }
    // a copy of the state (checkpoints): the rings (rank 1's: the peer card's, copied on that card's stream) and these bounds
    struct Bounds { int lo, hi, lo1, hi1; };
    Bounds bounds() const { return {lo, hi, lo1, hi1}; }
    void set_bounds(const Bounds & b) { lo = b.lo; hi = b.hi; lo1 = b.lo1; hi1 = b.hi1; }
    static size_t bytes() { return (size_t) dfl2::NL * dfl2::NKV * 2 * dfl2::CAP * dfl2::HD * 2; }
};

class DFlash2Drafter {
public:
    struct Opts {
        float logit_scale = NAN;   // NAN: the file's (none for Glimmer's drafter, as llama.cpp)
        float softcap = NAN;       // NAN: the file's
        int   n_max = dfl2::P;     // drafts a round at most (1..15)
        float p_min = 0.0f;        // stop the walk below this selector probability (0: never)
    };
    // path: the drafter GGUF; n_vocab: the target's vocabulary (the selector tables' rows must match); st: a stream on
    // the card that gets the weights (the current device). Throws on any shape / tensor mismatch (see DFlash2Spec).
    DFlash2Drafter(const std::string & path, int64_t n_vocab, DFlash2Target target, hipStream_t st, Opts o);
    DFlash2Drafter(const std::string & path, int64_t n_vocab, DFlash2Target target, hipStream_t st) : DFlash2Drafter(path, n_vocab, target, st, Opts{}) {}
    ~DFlash2Drafter();
    DFlash2Drafter(const DFlash2Drafter &) = delete;
    DFlash2Drafter & operator=(const DFlash2Drafter &) = delete;

    const DFlash2Spec & spec() const { return spec_; }
    const int * taps() const { return spec_.taps; }   // target layers whose INPUT rows to tap, in fc order
    int mask_token() const { return spec_.mask_token; }
    size_t weight_bytes() const;
    size_t host_weight_bytes() const { return host_slab_bytes_; }
    int host_layers() const { return host_plan_.host_layers; }
    bool host_offload() const { return host_plan_.active; }
    bool host_prefetch() const { return pf_plan_.prefetch_active; }
    int host_prefetch_slots() const { return pf_plan_.prefetch_slots; }
    // VRAM besides the weights: pass buffers + logits; each context adds DFlash2Ctx::bytes()
    static size_t scratch_bytes(int64_t n_vocab);
    // What the split over two cards (tsplit()) puts where, for the fit check (no card, no file: the shapes are the manifest's): off0:
    // bytes of the weights and of scratch_bytes() that card 0 does not hold, card1: those card 1 holds (its halves, and its copy of what
    // both have: norms, conv bases, mirrored buffers). Each context's ring is halved too. whole: the file's tensors, scratch_bytes()
    // and one context. bf16: the published file (BF16 small matrices), else a TQ1_0 repack, whose conv projections are whole on both cards
    struct Split { size_t off0 = 0, card1 = 0, whole = 0; };
    static Split split_bytes(int64_t n_vocab, bool bf16 = true);
    static bool split_on() {
        if (const char * v = getenv("G9_DFL_TSPLIT"); v && *v) return atoi(v) != 0;
        const char * v = getenv("G9_DFL_TS");
        return !v || atoi(v) != 0;
    }   // wanted, where the target's lm head is split over two cards (G9_DFL_TSPLIT or G9_DFL_TS)
    void set_stream(hipStream_t s) { st_ = s; }
    // optional: ingest chunks of >= 16 rows through the GEMM instead of matvecs, when the packed 16-column kernels are
    // off (not gfx900, G9_DFL_PK=0 or G9_MMQK_PK=0); with them, every Q4_K product of up to ING rows is one weight pass
    void set_gemm(Gemm * g) { gemm_ = g; }
    bool packed() const { return pk_ || w4_; }   // the Q4_K products read each matrix once for up to 16 rows
    bool w4() const { return w4_; }               // ... on k_gl_w4 (gl_w4.h, G9_DFL_W4=1, the default), else mmqk_pk_items
    bool tsplit() const { return ts_; }           // tensor-split across both cards (G9_DFL_TS=1 with G9_TSPLIT)

    // n tap rows [n][TW] fp32 on this card (layer taps[k]'s input at floats k * E of a row) at positions pos0 .. pos0 + n - 1.
    // pos0 < ctx.hi: positions from pos0 on are dropped first. pos0 > ctx.hi: a gap, the older context is dropped.
    // Only the last CAP rows of a long chunk are projected (the rest would leave the ring anyway). Queued on the stream.
    void ingest(DFlash2Ctx & ctx, const float * taps, int n, int pos0);
    // per-rank ingest (called concurrently on rank 0 / rank 1 from Glimmer::on_tap_rank inside ts_run)
    void ingest_rank(int rank, DFlash2Ctx & ctx, const float * taps, int n, int pos0);
    // keep positions < n_keep (the target rolled back / rejected tokens whose rows were ingested)
    static void trim(DFlash2Ctx & ctx, int n_keep);
    // ingest's bookkeeping (no GPU work): trims / drops for pos0, sets [lo, hi) to the state after the rows; n / pos0 become
    // the rows that are projected. Returns the rows skipped at the front (only the last CAP rows reach the ring).
    static int ingest_plan(DFlash2Ctx & ctx, int & n, int & pos0);

    // queue the draft of the block at pos (pos >= ctx.hi; == in the normal round): the anchor id_last there, MASK after.
    // n_want (-1: Opts::n_max): the most drafts draft_finish will be asked for. The lm head and the selector run for the first 8 of the 15
    // rows only when that is enough (G9_DFL_COMPACT_HEAD, default 1; 0: always 15): the same drafts and confidences, bit for bit, as
    // a row's logits and its place in the lattice depend on the rows before it only
    void draft_queue(DFlash2Ctx & ctx, int32_t id_last, int pos, int n_want = -1);
    // wait for the stream, walk the lattice: up to n_max tokens (at most the rows queued) into out (conf: the selector's probability of each)
    int draft_finish(int32_t * out, float * conf = nullptr, int n_max = -1, float p_min = -1.0f);
    // wait for the stream and extract top-K (2..4) candidates + probabilities per draft position from the already-computed lattice
    // (zero extra DFlash-2 forward pass!)
    int draft_tree_candidates(dfl2::TreeCand * out, int n_max = -1, int K = 3);
    // wait for the stream and build an expected-acceptance optimal sparse token tree (plus optional hybrid lookup branch)
    // directly from the already-computed lattice (zero extra DFlash-2 forward pass!)
    dfl2::TreeBuildResult draft_tree_finish(int32_t root_tok, const dfl2::TreeBuildOpts & opt, GlTreeSpec & tree);
    int draft(DFlash2Ctx & ctx, int32_t id_last, int pos, int32_t * out, float * conf = nullptr, int n_draft = -1) {
        if (n_draft > 0) n_draft = std::min(n_draft, opt_.n_max);   // never past the limit the drafter was made with
        draft_queue(ctx, id_last, pos, n_draft);
        return draft_finish(out, conf, n_draft);
    }
    // after draft_finish: the lattice of the last draft (host), for debugging / probabilistic walks; its rows
    const dfl2::LatticeRow * lattice() const { return lat_h_; }
    int lattice_rows() const { return n_head_; }
    void alloc_ctx(DFlash2Ctx & c);   // both rings now (else at the first ingest), so their addresses are settled
    void set_graphs(bool on);   // draft graphs off / on for this object (tests, A/B in one process)
    const float * hidden() const { return xn_.as<float>(); }   // [T][E] output_norm rows of the last draft (device)

    // ---- Wave 24 Track E: PEARL overlapped tap ingestion & speculative next-block pre-drafting (G9_DFL_PEARL=1) ----
    bool pearl_supported() const;
    bool pearl_active() const { return pearl_pending_ != 0 || pearl_ingest_pending_ != 0; }
    bool has_pre_draft() const { return pearl_pending_ != 0; }
    bool pearl_ingest_ready() const { return pearl_ingest_pending_ != 0; }
    // Lazily create dedicated non-blocking PEARL stream(s) & handoff events (idempotent, call on main thread before verify).
    void pearl_init();
    // Called from Glimmer's on_tap_rank / on_tap right after target layers finish: records ev_pearl_start_ on target stream,
    // queues tap ingestion for n contiguous rows onto pearl_st_, and records ev_pearl_ingest_ (zero host sync).
    void pre_ingest_rank(int rank, DFlash2Ctx & ctx, const float * taps, int n, int pos0);
    void pre_ingest(DFlash2Ctx & ctx, const float * taps, int n, int pos0);
    // GPU-side non-blocking wait on target stream(s) for ev_pearl_ingest_ (safe before commit_tree mutates tap_buffer).
    void pre_ingest_wait_on(hipStream_t st0, hipStream_t st1 = nullptr);
    // Finalize an ingest-only overlap (non-blocking GPU-side handoff from pearl_st_ -> st_, zero host sync).
    void pre_ingest_finish();
    // Launch speculative next-block DFlash-2 pre-draft on dedicated non-blocking pearl_st_ (overlaps target lm_head/argmax/commit).
    void pre_draft_start(DFlash2Ctx & ctx, int32_t pred_anchor, int pred_pos, int n_want = -1);
    // On PEARL hit: synchronize ev_pearl_done_ and walk the already-computed lattice (~0 ms draft latency!).
    int pre_draft_finish(int32_t * out, float * conf = nullptr, int n_max = -1, float p_min = -1.0f);
    // On PEARL miss / cancel / shutdown: cleanly synchronize pearl_st_ and discard speculative pre-draft (100% lossless).
    void pre_draft_discard();

private:
    struct PeerInit { const GGUFFile * f; const DFlash2Spec * spec; const DFlash2Host * host; int rank, dev; };
    DFlash2Drafter(const PeerInit & pi, DFlash2Target target, hipStream_t st, Opts o);
    void init_rank(const GGUFFile & f, const DFlash2Host & h);
    void mvq(const std::string & name, const void * q8, int K, float * out, int nt);
    // nw (<= GLW4_JOBS) matrices of one K on the same q8_1 rows: one k_gl_w4 launch (a launch each when it is off)
    void mvq_n(const std::string * names, int nw, const void * q8, int K, float * const * out, int nt);
    void mvq_y(const std::string & name, float * out, int nt);
    void mvq_n_y(const std::string * names, int nw, int K, float * const * out, int nt);
    void mvq_mat(const DevMat & W, const void * q8, int K, float * out, int nt);
    void mvq_n_mat(const DevMat * const * W, int nw, const void * q8, int K, float * const * out, int nt);
    void mvq_y_mat(const DevMat & W, float * out, int nt);
    void mvq_n_y_mat(const DevMat * const * W, int nw, int K, float * const * out, int nt);
    void smv(const std::string & name, const float * x, float * out, int nt, const uint32_t * xh = nullptr);   // a BF16 / TQ1R small matrix on fp32 (or fp16) rows
    const DevMat & M(const std::string & n) const;
    const float * V(const std::string & n) const;
    void ingest_rows(DevBuf & ring, const float * taps, int n, int pos0);   // n <= ING
    int ingest_chunk() const;               // rows an ingest_rows call
    struct Graphs;                          // draft graphs (docs/dev/decode-graphs.md), G9_DFL_GRAPH (default 1)
    std::unique_ptr<Graphs> gg_;
    bool gr_on_ = true;
    bool graph_ok();                        // this rank's draft has a graph form
    void load_q4k(const GGUFFile & f, const DFlash2Host & h);   // the Q4_K matrices in v4 layout (qm_), plus optional host offload slab
    void prefetch_enqueue(int l);           // async DMA host layer l into its HBM2 staging slot on copy_st_

    // G9_DFL_PROF=N (N >= 1; default off): GPU time of every stage of every draft and ingest (hip events between the
    // kernels, nothing recorded when off), averages printed every N drafts
    struct Prof;
    std::unique_ptr<Prof> prof_;
    void pmark(int cat);   // the time since the previous mark goes to cat (-1: a new sequence starts here)

    DFlash2Spec spec_;
    DFlash2Target tgt_;
    Opts opt_;
    hipStream_t st_;
    Gemm * gemm_ = nullptr;
    bool ts_ = false;
    bool p2p_ = false;                      // rank 0: bidirectional P2P with peer (else stage through pinned host RAM)
    int rank_ = 0, dev_ = 0;
    int nh_ = dfl2::NH, nkv_ = dfl2::NKV, f_ = dfl2::F;
    int64_t v_loc_ = 0, v_off_ = 0;
    std::unique_ptr<DFlash2Drafter> peer_;
    hipEvent_t ev_r1_ = nullptr;
    hipEvent_t ev_tap_ = nullptr;           // rank 0: signals taps / tap_copy_h_ ready for rank 1
    hipEvent_t ev_tap_h2d_ = nullptr;       // rank 1: signals tap_copy_h_ upload finished
    bool tap_h2d_pending_ = false;
    DevBuf tap_copy_;                       // rank 1 fallback if caller passes a non-mirrored taps pointer
    float * tap_copy_h_ = nullptr;          // rank 0 pinned staging for non-mirrored taps when !p2p_
    size_t tap_copy_h_cap_ = 0;
    int * cand_h_ = nullptr;                // rank 0 pinned staging for rank 1 top-K merge when !p2p_
    float * cval_h_ = nullptr;
    std::unique_ptr<Weights> w_;            // the F32 vectors (norms)
    std::map<std::string, DevMat> qm_;      // the Q4_K matrices, v4 layout (VRAM or mapped pinned GTT via load_q4k)
    DevBuf q4_;                             // VRAM arena for resident Q4_K matrices
    // Wave 26 Track E: G9_DFL_HOST mapped pinned host slab & async HBM2 ping-pong prefetch
    dfl2::HostSpec host_spec_{};
    dfl2::HostPlan host_plan_{};
    dfl2::HostPlan pf_plan_{};
    void * host_slab_ = nullptr;            // hipHostMallocMapped | hipHostMallocPortable | hipHostMallocNonCoherent
    uint8_t * host_dev_ = nullptr;          // GPU-addressable device pointer for host_slab_
    size_t host_slab_bytes_ = 0;
    size_t host_conv_off_ = 0;              // byte offset in host_slab_ reserved for host_conv small matrices
    size_t host_sel_off_ = 0;               // byte offset in host_slab_ reserved for host_sel tables
    struct HostLayerInfo {
        size_t host_off = 0;                // contiguous layer start offset in host_slab_
        size_t bytes = 0;                   // contiguous bytes for all 7 Q4_K matrices of this layer
        size_t rel[7] = {};                 // relative offsets: {q, k, v, output, gate, up, down}
        V4Layout L[7] = {};
    };
    std::vector<HostLayerInfo> host_layer_info_;      // [host_layers] for layers [first_host .. NL-1]
    hipStream_t copy_st_ = nullptr;
    DevBuf pf_slots_[2];                              // 1 or 2 HBM2 staging buffers
    hipEvent_t pf_ready_ev_[2] = {};                  // copy_st_ -> st_
    hipEvent_t pf_done_ev_[2] = {};                   // st_ -> copy_st_
    std::vector<std::array<DevMat, 7>> pf_mats_;      // persistent staged DevMats [host_layers][7]
    const uint8_t * sel_dev_ = nullptr;               // device pointer to sel_pred + sel_succ (VRAM or mapped host)
    size_t sel_bytes_ = 0;
    bool pk_ = false;                       // mvq on mmqk_pk_items
    bool w4_ = false;                       // mvq on k_gl_w4 (G9_DFL_W4, default 1; ahead of pk_)
    DevBuf w4y_;                            // k_gl_w4's packed activations (this stream's)
    DevBuf items_;                          // mmqk_pk items for nt = 1 .. ING rows: [nt - 1][ING / 16][2] ints
    DevBuf smvp_;                           // k_smv split-K partials
    float lscale_ = 0, cap_pre_ = 0, cap_post_ = 0;
    struct SmallDev { ggml_type type = GGML_TYPE_COUNT; bool f16 = false; int64_t K = 0, N = 0; int k_off = 0, ldx = 0; const uint16_t * bf = nullptr; const uint32_t * codes = nullptr; const float * d = nullptr; };
    std::map<std::string, SmallDev> sm_;
    bool sel_tq1_ = false;
    DevBuf sm_arena_, sel_, cbase_, rope_inv_;
    DevBuf x_, xn_, xnh_, qa_, qb_, dyn_, q_, k_, v_, part_, g_, u_, mrow_;
    DevBuf fq_, fo_, fx_, fk_, fv_;          // ingest
    DevBuf logits_, cand_, cval_, lat_;      // head
    DevBuf cand_peer_, cval_peer_;           // rank 0: receives rank 1's top-TOP candidates (P * TOP)
    DevBuf gate_;
    float * erow_h_ = nullptr;               // pinned: the anchor's embedding row
    dfl2::LatticeRow * lat_h_ = nullptr;     // pinned: the lattice of the last draft
    int last_anchor_ = -1, pending_ = 0, n_head_ = dfl2::P;   // n_head_: the last draft's lm head rows
    // PEARL dedicated non-blocking stream & handoff events (created lazily only when G9_DFL_PEARL / G9_DFL_ASYNC_FEED is enabled)
    hipStream_t pearl_st_ = nullptr;
    hipEvent_t ev_pearl_start_ = nullptr;
    hipEvent_t ev_pearl_ingest_ = nullptr;
    hipEvent_t ev_pearl_done_ = nullptr;
    int pearl_ingest_pending_ = 0;
    int pearl_pending_ = 0;
};

} // namespace g9
#endif // !G9_GL_TREE_HEADER_ONLY
