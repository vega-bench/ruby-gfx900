#pragma once
#include "cards.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef G9_CASCADE_HOST_ONLY
#include "ckpt.h"
#include "config.h"
#include "device.h"
#include "fit.h"
#include <functional>
#include <memory>
#endif

namespace g9 {

// ---- Cascade-3 30B-A3B geometry & host-only planning / speculation helpers (no HIP required)

constexpr int CASCADE_N_LAYER = 52;
constexpr int CASCADE_N_EMBD = 2688;
constexpr int CASCADE_N_VOCAB = 131072;
constexpr int CASCADE_N_SSM = 23;
constexpr int CASCADE_N_ATTN = 6;
constexpr int CASCADE_N_MOE = 23;
constexpr int CASCADE_HEAD_DIM = 128;
constexpr int CASCADE_N_Q_HEAD = 32;
constexpr int CASCADE_N_KV_HEAD = 2;
constexpr int CASCADE_GQA = 16;
constexpr int CASCADE_CHUNK = 128;
constexpr int CASCADE_TIGHT_CHUNK = 64;
constexpr int CASCADE_SPEC_MAX = 16;
// Low-bit KV FP16 window: 8 attention sinks + 64 recent tokens in a 96-row ring (>= 64 + 16 spec rollback slack).
constexpr int CASCADE_KV_SINK = 8;
constexpr int CASCADE_KV_RECENT = 64;
constexpr int CASCADE_KV_RING = 96;
constexpr int CASCADE_KV_WIN_ROWS = CASCADE_KV_SINK + CASCADE_KV_RING; // 104 rows
constexpr int CASCADE_KV_SUBBATCH = 32;                                // <= CASCADE_KV_RING - CASCADE_KV_RECENT
constexpr int CASCADE_KV_ROTOR_STAGES = 4;                             // 4 butterfly stages mix 64 dims = 1 quant group
// Includes padded expert tiles, Q8 activations and the dense projection buffers.
constexpr size_t CASCADE_SCRATCH_BYTES = 56ull << 20;
constexpr size_t CASCADE_SSM_RECURRENT_FLOATS = 4096ull * 128 + 6144ull * 3; // 542,720 floats / SSM layer
constexpr size_t CASCADE_SSM_LAYER_BYTES = CASCADE_SSM_RECURRENT_FLOATS * 4; // 2,170,880 bytes / SSM layer
constexpr size_t CASCADE_ATTN_KV_PER_TOK = 512ull * 2;                       // 1,024 bytes / Attn layer / tok (K+V f16)
constexpr size_t CASCADE_VERIFY_LOGITS_BYTES = size_t(CASCADE_SPEC_MAX) * CASCADE_N_VOCAB * 4; // 8 MiB
constexpr size_t CASCADE_COMM_OVERHEAD_BYTES = 16ull << 20; // CommN mailboxes + channels for chunk*2688 fp32
constexpr size_t CASCADE_RESERVE_BYTES = 512ull << 20;
constexpr size_t CASCADE_TIGHT_RESERVE_BYTES = 160ull << 20;

enum class CascadeKvType : int { F16 = 0, Q8_0 = 1, ROTOR4 = 2 };

inline const char *cascade_kv_name(CascadeKvType t) {
    return t == CascadeKvType::ROTOR4 ? "rotor4" : (t == CascadeKvType::Q8_0 ? "q8_0" : "f16");
}

inline CascadeKvType cascade_parse_kv(const std::string &v) {
    if (v.empty() || v == "f16")
        return CascadeKvType::F16;
    if (v == "q8_0")
        return CascadeKvType::Q8_0;
    if (v == "rotor4")
        return CascadeKvType::ROTOR4;
    throw std::runtime_error("G9_KV=" + v + ": Cascade-3's KV cache is f16, q8_0 or rotor4");
}

constexpr size_t cascade_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

// Bytes per (token, KV head) row for D = 128 (matches kv_rotor_row_bytes in src/kernels/kv_rotor.h):
//   F16:    128 * 2 = 256 B
//   Q8_0:   128 + (128 / 64) * 4 = 136 B  (1.88x smaller)
//   ROTOR4:  64 + (128 / 64) * 4 =  72 B  (3.56x smaller)
constexpr size_t cascade_kv_row_bytes(CascadeKvType t) {
    return t == CascadeKvType::F16 ? 256u : (t == CascadeKvType::Q8_0 ? 136u : 72u);
}

// Bytes per Attention layer per token (K + V across CASCADE_N_KV_HEAD = 2 heads):
//   F16: 1,024 B, Q8_0: 544 B, ROTOR4: 288 B.
constexpr size_t cascade_kv_per_tok(CascadeKvType t) {
    return 2u * size_t(CASCADE_N_KV_HEAD) * cascade_kv_row_bytes(t);
}

// Fixed FP16 sink+recent window bytes per Attention layer (kf or vf half: 104 * 2 * 128 * 2 = 53,248 B; total 106,496 B).
constexpr size_t cascade_kv_win_half_bytes() {
    return size_t(CASCADE_KV_WIN_ROWS) * size_t(CASCADE_N_KV_HEAD) * size_t(CASCADE_HEAD_DIM) * 2u;
}

constexpr size_t cascade_kv_window_bytes(CascadeKvType t) {
    return t == CascadeKvType::F16 ? 0u : 2u * cascade_kv_win_half_bytes();
}

// Total device allocation bytes for one Attention layer at context length `ctx`.
constexpr size_t cascade_kv_layer_alloc_bytes(CascadeKvType t, int ctx) {
    if (t == CascadeKvType::F16)
        return size_t(ctx) * cascade_kv_per_tok(CascadeKvType::F16);
    const size_t q_half = cascade_align256(size_t(ctx) * size_t(CASCADE_N_KV_HEAD) * cascade_kv_row_bytes(t));
    return 2u * q_half + cascade_kv_window_bytes(t);
}

// Minimum exact scratch bytes needed by Cascade::forward() for a given effective chunk size C in [16, 128].
constexpr size_t cascade_scratch_min_bytes(int eff_chunk) {
    const size_t c = size_t(eff_chunk);
    const size_t padded = c * 6u + 128u * 7u;
    return (131072u + c * (3u * 2688u + 10304u + 4096u + 18u) + padded * (1856u + 2688u + 756u + 5u) + 2u) * 4u;
}

// Allocated scratch bytes for a given effective chunk size:
//   chunk=128 -> 56 MiB (historical constant)
//   chunk=64  -> 32 MiB (min 31.89 MiB; saves 24 MiB/card under G9_VRAM_TIGHT=1)
//   chunk=32  -> 26 MiB (min 25.26 MiB; saves 30 MiB/card)
//   chunk=16  -> 22 MiB (min 21.95 MiB; saves 34 MiB/card)
constexpr size_t cascade_scratch_bytes(int eff_chunk) {
    if (eff_chunk >= CASCADE_CHUNK)
        return CASCADE_SCRATCH_BYTES;
    const size_t min_b = cascade_scratch_min_bytes(eff_chunk);
    constexpr size_t MiB = 1ull << 20;
    return ((min_b + MiB - 1u) / MiB) * MiB;
}

static_assert(cascade_scratch_bytes(128) == CASCADE_SCRATCH_BYTES);
static_assert(cascade_scratch_bytes(128) >= cascade_scratch_min_bytes(128));
static_assert(cascade_scratch_bytes(64) == (32ull << 20));
static_assert(cascade_scratch_bytes(64) >= cascade_scratch_min_bytes(64));
static_assert(cascade_scratch_bytes(32) >= cascade_scratch_min_bytes(32));
static_assert(cascade_scratch_bytes(16) >= cascade_scratch_min_bytes(16));

// ---- Environment configuration helpers (pure C++17, host-testable) ----

inline bool cascade_vram_tight_env() {
    const char *e = std::getenv("G9_VRAM_TIGHT");
    return e && *e && std::atoi(e) != 0;
}

// Default ON (1): keeps token_embd.weight in zero-copy pinned mapped host RAM (saves 231-357 MiB VRAM on Stage 0).
inline bool cascade_host_embd_env() {
    const char *e = std::getenv("G9_CASCADE_HOST_EMBD");
    if (e && *e)
        return std::atoi(e) != 0;
    return true;
}

// Default OFF (0), auto-ON when G9_VRAM_TIGHT=1: keeps SSM state_bak in pinned host RAM (saves ~25 MiB/card).
inline bool cascade_host_bak_env() {
    const char *e = std::getenv("G9_CASCADE_HOST_BAK");
    if (e && *e)
        return std::atoi(e) != 0;
    return cascade_vram_tight_env();
}

// Default 512 MiB, or 160 MiB when G9_VRAM_TIGHT=1; explicit G9_CASCADE_RESERVE_MB always wins.
inline uint64_t cascade_reserve_bytes_env() {
    const char *e = std::getenv("G9_CASCADE_RESERVE_MB");
    if (e && *e) {
        const int mb = std::atoi(e);
        return mb > 0 ? (uint64_t(mb) << 20) : 0ull;
    }
    return cascade_vram_tight_env() ? CASCADE_TIGHT_RESERVE_BYTES : CASCADE_RESERVE_BYTES;
}

// Default 128, or 64 when G9_VRAM_TIGHT=1; explicit G9_CASCADE_CHUNK clamped to [CASCADE_SPEC_MAX, CASCADE_CHUNK].
inline int cascade_chunk_env() {
    const char *e = std::getenv("G9_CASCADE_CHUNK");
    if (e && *e)
        return std::max(CASCADE_SPEC_MAX, std::min(CASCADE_CHUNK, std::atoi(e)));
    return cascade_vram_tight_env() ? CASCADE_TIGHT_CHUNK : CASCADE_CHUNK;
}

inline CascadeKvType cascade_kv_env() {
    const char *e = std::getenv("G9_KV");
    return (e && *e) ? cascade_parse_kv(e) : CascadeKvType::F16;
}

inline constexpr char CASCADE_LAYER_PATTERN[CASCADE_N_LAYER + 1] =
    "SESESAESESESAESESESAESESESAESESESAESESESESAESESESESE";

struct CascadeLayerCost {
    char kind = 0;            // 'S' (Mamba-2 SSM), 'E' (128-expert MoE), 'A' (Attention)
    uint64_t weight_bytes = 0;
    uint64_t state_bytes = 0; // CASCADE_SSM_LAYER_BYTES for 'S', else 0
    uint64_t kv_per_tok = 0;  // CASCADE_ATTN_KV_PER_TOK for 'A', else 0
};

struct CascadeStagePlan {
    int stage = 0;
    int dev = 0;
    int lo = 0, hi = 0; // owns layers [lo, hi)
    int n_ssm = 0, n_attn = 0, n_moe = 0;
    bool has_embed = false;      // stage 0
    bool has_head = false;       // last stage
    bool host_embed = false;     // stage 0 keeps token_embd.weight in pinned mapped host RAM (0 VRAM)
    bool host_state_bak = false; // state_bak kept in pinned host RAM (0 VRAM)
    CascadeKvType kv_type = CascadeKvType::F16;
    uint64_t weights = 0;
    uint64_t state_bytes = 0;
    uint64_t state_bak_bytes = 0;
    uint64_t kv_per_tok = 0;
    uint64_t kv_window_bytes = 0; // fixed FP16 sink+recent window across stage's attention layers
    uint64_t scratch = 0;
    uint64_t reserve = 0;
    uint64_t free_bytes = 0;
    uint64_t total_bytes = 0;
    int max_ctx = 0;
    bool fits = true;

    uint64_t fixed_bytes() const {
        return weights + state_bytes + state_bak_bytes + kv_window_bytes + scratch + reserve;
    }
    uint64_t need_bytes(int ctx) const { return fixed_bytes() + uint64_t(std::max(0, ctx)) * kv_per_tok; }
};

struct CascadeSplitPlan {
    std::vector<int> devs;
    std::vector<int> cuts; // devs.size() - 1 cut points (empty for 1 card)
    std::vector<CascadeStagePlan> stages;
    bool explicit_cuts = false;
    bool host_embd = false;
    bool host_state_bak = false;
    CascadeKvType kv_type = CascadeKvType::F16;
    int eff_chunk = CASCADE_CHUNK;
    int max_ctx = 0;
    int tight_stage = 0;
    bool fits = true;
};

struct CascadePlanOpts {
    int want_ctx = 0; // 0: maximize ctx; >0: check fit for want_ctx
    int ctx_cap = 1048576;
    uint64_t scratch_bytes = CASCADE_SCRATCH_BYTES;
    uint64_t reserve_bytes = CASCADE_RESERVE_BYTES;
    bool spec_buffers = true;
    bool host_embd = false;      // true: token_embd.weight in pinned mapped host RAM (0 VRAM on stage 0)
    bool host_state_bak = false; // true: state_bak in pinned host RAM (0 VRAM on all stages)
    CascadeKvType kv_type = CascadeKvType::F16;
    int eff_chunk = CASCADE_CHUNK;
};

inline CascadePlanOpts cascade_plan_opts_from_env(int want_ctx = 0, int ctx_cap = 1048576) {
    CascadePlanOpts opts;
    opts.want_ctx = want_ctx;
    opts.ctx_cap = ctx_cap;
    opts.host_embd = cascade_host_embd_env();
    opts.host_state_bak = cascade_host_bak_env();
    opts.kv_type = cascade_kv_env();
    opts.eff_chunk = cascade_chunk_env();
    opts.scratch_bytes = cascade_scratch_bytes(opts.eff_chunk);
    opts.reserve_bytes = cascade_reserve_bytes_env();
    opts.spec_buffers = true;
    return opts;
}

inline int cascade_stage_max_ctx(uint64_t free_b, uint64_t fixed_b, uint64_t kv_per_tok, int ctx_cap) {
    if (free_b == 0)
        return ctx_cap; // unconstrained offline balance mode
    if (fixed_b >= free_b)
        return 0;
    const uint64_t room = free_b - fixed_b;
    if (kv_per_tok == 0)
        return ctx_cap;
    const uint64_t raw = std::min<uint64_t>(uint64_t(ctx_cap), room / kv_per_tok);
    return int((raw / 256) * 256);
}

// Plans a 1..8 stage pipeline split of Cascade-3's 52 layers.
// - S == 1: single-card passthrough [0, 52).
// - explicit_cuts non-empty: validates exact S - 1 strictly increasing layer cuts in [1, 51].
// - explicit_cuts empty (S >= 2): 3-pass DP maximizing bottleneck max_ctx, then maximizing bottleneck VRAM slack
//   (balancing weights on homogeneous cards and proportionally sizing for heterogeneous VRAM), then minimizing
//   slack variance across all stages.
inline CascadeSplitPlan plan_cascade_split(const std::vector<int> &devs, const std::vector<int> &explicit_cuts,
                                           const std::vector<CascadeLayerCost> &layers, uint64_t embed_bytes,
                                           uint64_t head_bytes, const std::vector<uint64_t> &card_free,
                                           const std::vector<uint64_t> &card_total,
                                           const CascadePlanOpts &opts = {}) {
    const int L = int(layers.size());
    const int S = int(devs.size());
    if (L != CASCADE_N_LAYER)
        throw std::invalid_argument("Cascade planner: expected 52 layers");
    if (S < 1 || S > G9_MAX_CARDS || S > L)
        throw std::invalid_argument("Cascade planner: invalid stage count");
    if (!card_free.empty() && int(card_free.size()) != S)
        throw std::invalid_argument("Cascade planner: card_free size mismatch");
    if (!card_total.empty() && int(card_total.size()) != S)
        throw std::invalid_argument("Cascade planner: card_total size mismatch");

    // Prefix sums for O(1) stage evaluation.
    const uint64_t vram_embed_bytes = opts.host_embd ? 0ull : embed_bytes;
    const uint64_t win_per_attn = cascade_kv_window_bytes(opts.kv_type);
    std::vector<uint64_t> pw(L + 1, 0), ps(L + 1, 0), pk(L + 1, 0);
    std::vector<int> nssm(L + 1, 0), nattn(L + 1, 0), nmoe(L + 1, 0);
    for (int i = 0; i < L; ++i) {
        pw[i + 1] = pw[i] + layers[i].weight_bytes;
        ps[i + 1] = ps[i] + layers[i].state_bytes;
        const uint64_t layer_kv = (layers[i].kind == 'A' && opts.kv_type != CascadeKvType::F16)
                                      ? cascade_kv_per_tok(opts.kv_type)
                                      : layers[i].kv_per_tok;
        pk[i + 1] = pk[i] + layer_kv;
        nssm[i + 1] = nssm[i] + (layers[i].kind == 'S' ? 1 : 0);
        nattn[i + 1] = nattn[i] + (layers[i].kind == 'A' ? 1 : 0);
        nmoe[i + 1] = nmoe[i] + (layers[i].kind == 'E' ? 1 : 0);
    }

    // Divide a card's free VRAM evenly when G9_ALLOW_DUP_DEVS puts multiple stages on the same card.
    std::vector<uint64_t> stage_free(S, 0), stage_total(S, 0);
    bool any_free = false;
    for (int s = 0; s < S; ++s) {
        const int dup = int(std::count(devs.begin(), devs.end(), devs[s]));
        stage_free[s] = card_free.empty() ? 0 : card_free[s] / uint64_t(std::max(1, dup));
        stage_total[s] = card_total.empty() ? 0 : card_total[s];
        if (stage_free[s] > 0)
            any_free = true;
    }

    auto make_stage = [&](int s, int lo, int hi) -> CascadeStagePlan {
        CascadeStagePlan st;
        st.stage = s;
        st.dev = devs[s];
        st.lo = lo;
        st.hi = hi;
        st.n_ssm = nssm[hi] - nssm[lo];
        st.n_attn = nattn[hi] - nattn[lo];
        st.n_moe = nmoe[hi] - nmoe[lo];
        st.has_embed = (s == 0);
        st.has_head = (s == S - 1);
        st.host_embed = st.has_embed && opts.host_embd;
        st.host_state_bak = opts.spec_buffers && opts.host_state_bak;
        st.kv_type = opts.kv_type;
        st.weights = (pw[hi] - pw[lo]) + (st.has_embed ? vram_embed_bytes : 0) + (st.has_head ? head_bytes : 0);
        st.state_bytes = ps[hi] - ps[lo];
        st.state_bak_bytes = (opts.spec_buffers && !opts.host_state_bak) ? st.state_bytes : 0;
        st.kv_per_tok = pk[hi] - pk[lo];
        st.kv_window_bytes = uint64_t(st.n_attn) * win_per_attn;
        st.scratch = opts.scratch_bytes + (st.has_head && opts.spec_buffers ? CASCADE_VERIFY_LOGITS_BYTES : 0) +
                     (S > 1 ? CASCADE_COMM_OVERHEAD_BYTES : 0);
        st.reserve = opts.reserve_bytes;
        st.free_bytes = stage_free[s];
        st.total_bytes = stage_total[s];
        st.max_ctx = cascade_stage_max_ctx(st.free_bytes, st.fixed_bytes(), st.kv_per_tok, opts.ctx_cap);
        if (st.free_bytes == 0) {
            st.fits = true;
        } else if (opts.want_ctx > 0) {
            st.fits = st.need_bytes(opts.want_ctx) <= st.free_bytes;
        } else {
            st.fits = st.max_ctx >= 256;
        }
        return st;
    };

    CascadeSplitPlan out;
    out.devs = devs;
    out.host_embd = opts.host_embd;
    out.host_state_bak = opts.host_state_bak;
    out.kv_type = opts.kv_type;
    out.eff_chunk = opts.eff_chunk;

    if (S == 1) {
        if (!explicit_cuts.empty())
            throw std::invalid_argument("Cascade planner: single-card mode takes no layer cuts");
        out.stages.push_back(make_stage(0, 0, L));
    } else if (!explicit_cuts.empty()) {
        if (int(explicit_cuts.size()) != S - 1)
            throw std::invalid_argument("Cascade planner: explicit cuts count must equal stages - 1");
        for (int i = 0; i < S - 1; ++i) {
            if (explicit_cuts[i] < (i ? explicit_cuts[i - 1] + 1 : 1) || explicit_cuts[i] >= L)
                throw std::invalid_argument("Cascade planner: explicit cuts must strictly increase within [1, 51]");
        }
        out.explicit_cuts = true;
        out.cuts = explicit_cuts;
        for (int s = 0; s < S; ++s) {
            const int lo = s ? explicit_cuts[s - 1] : 0;
            const int hi = s == S - 1 ? L : explicit_cuts[s];
            out.stages.push_back(make_stage(s, lo, hi));
        }
    } else {
        // Virtual uniform budget when card_free is all 0 (weight-only offline balancing).
        const uint64_t total_fixed_est =
            pw[L] + vram_embed_bytes + head_bytes +
            ((opts.spec_buffers && !opts.host_state_bak) ? 2 : 1) * ps[L] +
            uint64_t(nattn[L]) * win_per_attn +
            uint64_t(S) * (opts.scratch_bytes + opts.reserve_bytes + CASCADE_COMM_OVERHEAD_BYTES) +
            CASCADE_VERIFY_LOGITS_BYTES +
            uint64_t(std::max(0, opts.want_ctx)) * pk[L];
        const uint64_t virt_budget = total_fixed_est + (1ull << 30);

        auto stage_slack = [&](const CascadeStagePlan &st) -> int64_t {
            const uint64_t budget = any_free ? st.free_bytes : virt_budget;
            const uint64_t need = st.need_bytes(opts.want_ctx);
            return int64_t(budget) - int64_t(need);
        };

        auto at = [&](int s, int h) -> size_t { return size_t(s) * size_t(L + 1) + size_t(h); };
        auto for_each_span = [&](const auto &fn) {
            for (int s = 0; s < S; ++s) {
                const int h_lo = (s == S - 1) ? L : (s + 1);
                const int h_hi = L - (S - 1 - s);
                for (int h = h_lo; h <= h_hi; ++h) {
                    const int l_lo = s ? s : 0;
                    const int l_hi = s ? h : 1;
                    for (int l = l_lo; l < l_hi; ++l)
                        fn(s, l, h);
                }
            }
        };

        // Pass 1: maximize bottleneck stage max_ctx (or feasibility of want_ctx).
        std::vector<int> dp_ctx(size_t(S) * size_t(L + 1), -1);
        for_each_span([&](int s, int l, int h) {
            const CascadeStagePlan st = make_stage(s, l, h);
            const int metric = (opts.want_ctx > 0 && any_free) ? (st.fits ? 1 : 0) : st.max_ctx;
            if (s == 0) {
                dp_ctx[at(s, h)] = std::max(dp_ctx[at(s, h)], metric);
            } else if (dp_ctx[at(s - 1, l)] >= 0) {
                dp_ctx[at(s, h)] = std::max(dp_ctx[at(s, h)], std::min(dp_ctx[at(s - 1, l)], metric));
            }
        });
        const int best_ctx = dp_ctx[at(S - 1, L)];

        // Pass 2: among cuts reaching best_ctx on every stage, maximize the minimum VRAM slack across stages.
        const int64_t NEG_INF = std::numeric_limits<int64_t>::min() / 4;
        std::vector<int64_t> dp_slack(size_t(S) * size_t(L + 1), NEG_INF);
        for_each_span([&](int s, int l, int h) {
            const CascadeStagePlan st = make_stage(s, l, h);
            const int metric = (opts.want_ctx > 0 && any_free) ? (st.fits ? 1 : 0) : st.max_ctx;
            if (metric < best_ctx)
                return;
            const int64_t sl = stage_slack(st);
            if (s == 0) {
                dp_slack[at(s, h)] = std::max(dp_slack[at(s, h)], sl);
            } else if (dp_slack[at(s - 1, l)] > NEG_INF) {
                dp_slack[at(s, h)] = std::max(dp_slack[at(s, h)], std::min(dp_slack[at(s - 1, l)], sl));
            }
        });
        const int64_t best_slack = dp_slack[at(S - 1, L)];

        // Pass 3: among cuts reaching best_ctx and best_slack on every stage, minimize sum(slack_s^2),
        // which minimizes the variance of VRAM headroom across all stages (balances non-bottleneck stages too!).
        const double INF_D = std::numeric_limits<double>::infinity();
        std::vector<double> dp_var(size_t(S) * size_t(L + 1), INF_D);
        std::vector<int> from(size_t(S) * size_t(L + 1), -1);
        for_each_span([&](int s, int l, int h) {
            const CascadeStagePlan st = make_stage(s, l, h);
            const int metric = (opts.want_ctx > 0 && any_free) ? (st.fits ? 1 : 0) : st.max_ctx;
            if (metric < best_ctx)
                return;
            const int64_t sl = stage_slack(st);
            if (sl < best_slack)
                return;
            const double cost = double(sl) * double(sl);
            if (s == 0) {
                if (cost < dp_var[at(s, h)]) {
                    dp_var[at(s, h)] = cost;
                    from[at(s, h)] = 0;
                }
            } else if (std::isfinite(dp_var[at(s - 1, l)])) {
                const double cand = dp_var[at(s - 1, l)] + cost;
                if (cand < dp_var[at(s, h)]) {
                    dp_var[at(s, h)] = cand;
                    from[at(s, h)] = l;
                }
            }
        });

        out.cuts.resize(S - 1);
        int cur = L;
        for (int s = S - 1; s > 0; --s) {
            cur = from[at(s, cur)];
            if (cur <= 0 || cur >= L)
                throw std::runtime_error("Cascade planner: failed to reconstruct balanced layer cuts");
            out.cuts[s - 1] = cur;
        }
        for (int s = 0; s < S; ++s) {
            const int lo = s ? out.cuts[s - 1] : 0;
            const int hi = s == S - 1 ? L : out.cuts[s];
            out.stages.push_back(make_stage(s, lo, hi));
        }
    }

    out.max_ctx = out.stages[0].max_ctx;
    out.tight_stage = 0;
    out.fits = true;
    for (int s = 0; s < S; ++s) {
        if (out.stages[s].max_ctx < out.max_ctx) {
            out.max_ctx = out.stages[s].max_ctx;
            out.tight_stage = s;
        }
        if (!out.stages[s].fits)
            out.fits = false;
    }
    return out;
}

// Host-side speculative verification & history rollback state machine (shared between Cascade and unit tests).
struct CascadeCommitAction {
    bool restore_snapshot = false; // true iff n_accept < K (must restore SSM/conv state snapshot)
    int replay_n = 0;              // tokens[0..replay_n-1] to replay from snapshot (0 if full accept or full rollback)
    int logits_row = -1;           // verify_logits row to copy into main logits buffer (-1 if n_accept == 0)
};

struct CascadeSpecState {
    std::vector<int32_t> history;
    std::vector<int32_t> pending;
    int capacity = 0;
    int spec_max = CASCADE_SPEC_MAX;
    int vocab = CASCADE_N_VOCAB;
    bool snapshot_valid = false;
    size_t snapshot_pos = 0;
    uint64_t verify_calls = 0;
    uint64_t rollback_calls = 0;
    uint64_t tokens_verified = 0;
    uint64_t tokens_accepted = 0;

    CascadeSpecState() = default;
    CascadeSpecState(int cap, int smax = CASCADE_SPEC_MAX, int voc = CASCADE_N_VOCAB)
        : capacity(cap), spec_max(smax), vocab(voc) {}

    bool has_pending() const { return !pending.empty(); }
    int pending_width() const { return int(pending.size()); }
    int n_past() const { return int(history.size()); }

    void ensure_idle(const char *what) const {
        if (!pending.empty())
            throw std::logic_error(std::string("Cascade: ") + what + " called before commit_verify");
    }

    void reset() {
        history.clear();
        pending.clear();
        snapshot_valid = false;
        snapshot_pos = 0;
    }

    void push_history(const int32_t *tokens, int n) {
        ensure_idle("push_history");
        history.insert(history.end(), tokens, tokens + n);
    }

    void resume(const int32_t *seq, size_t n) {
        ensure_idle("resume");
        if (n > size_t(capacity))
            throw std::out_of_range("Cascade resume exceeds capacity");
        history.assign(seq, seq + n);
    }

    void begin_verify(const int32_t *tokens, int K) {
        ensure_idle("verify_n");
        if (K < 1 || K > spec_max)
            throw std::invalid_argument("Cascade verify_n width out of range (1.." + std::to_string(spec_max) + ")");
        if (!tokens)
            throw std::invalid_argument("Cascade verify_n null tokens");
        if (history.size() + size_t(K) > size_t(capacity))
            throw std::out_of_range("Cascade verify_n exceeds context capacity");
        for (int i = 0; i < K; ++i) {
            if (tokens[i] < 0 || tokens[i] >= vocab)
                throw std::out_of_range("Cascade verify_n token out of range");
        }
        pending.assign(tokens, tokens + K);
        snapshot_valid = true;
        snapshot_pos = history.size();
        ++verify_calls;
        tokens_verified += uint64_t(K);
    }

    CascadeCommitAction commit_verify(int n_accept) {
        if (pending.empty())
            throw std::logic_error("Cascade: commit_verify without active verify_n");
        const int K = int(pending.size());
        if (n_accept < 0 || n_accept > K)
            throw std::invalid_argument("Cascade commit_verify n_accept out of range (0.." + std::to_string(K) + ")");
        CascadeCommitAction act;
        if (n_accept == K) {
            act.restore_snapshot = false;
            act.replay_n = 0;
            act.logits_row = K - 1;
            history.insert(history.end(), pending.begin(), pending.end());
        } else {
            act.restore_snapshot = true;
            act.replay_n = n_accept;
            act.logits_row = n_accept > 0 ? n_accept - 1 : -1;
            ++rollback_calls;
            // Note: caller replays pending[0..n_accept-1] from restored snapshot (which pushes history if replay_n > 0).
            if (n_accept > 0)
                history.insert(history.end(), pending.begin(), pending.begin() + n_accept);
        }
        tokens_accepted += uint64_t(n_accept);
        pending.clear();
        snapshot_valid = false;
        return act;
    }
};

#ifndef G9_CASCADE_HOST_ONLY

class Cascade {
    struct Engine;
    std::unique_ptr<Engine> engine;
    CascadeSpecState spec_;
    int capacity;
    void forward(const int32_t *, int, bool, bool = false, bool = true);
    std::vector<char> snapshot_state() const;
    friend struct CascadeFixture;

  public:
    static constexpr int chunk = CASCADE_CHUNK;
    static constexpr int spec_max_cols = CASCADE_SPEC_MAX;
    // Includes padded expert tiles, Q8 activations and the dense projection buffers.
    static constexpr size_t scratch_bytes = CASCADE_SCRATCH_BYTES;
    static bool matches(const ModelConfig &m) {
        return m.arch == Arch::NEMOTRON && m.qwen.n_layer == 52 && m.qwen.n_embd == 2688 && m.qwen.n_expert == 128;
    }
    static size_t validate(const GGUFFile &, const ModelConfig &, std::vector<const TensorInfo *> &);
    Cascade(const GGUFFile &, int ctx);
    ~Cascade();
    void reset();
    void rewind(size_t pos);
    void decode(int32_t token);
    bool prefill(const std::vector<int32_t> &tokens, const std::function<bool()> &cancelled = {});
    void logits_to_host(float *);

    // Lossless multi-column speculative verification (K = 1..16).
    // verify_n(tokens, K): snapshots SSM/conv recurrent states, runs K columns bit-identical to sequential decode(),
    //   and computes logits for all K rows [0..K-1].
    // verify_argmax(ids): returns K argmax token IDs matching std::max_element on each row.
    // verify_logits_to_host(row, out): copies row's 131,072 fp32 logits to host.
    // commit_verify(n_accept): commits tokens[0..n_accept-1] (0 <= n_accept <= K). On partial accept (n_accept < K),
    //   restores the SSM/conv snapshot and replays tokens[0..n_accept-1] (skipping lm_head) for 100% bit-exact state.
    int spec_max() const { return spec_max_cols; }
    void verify_n(const int32_t *tokens, int K);
    void verify_argmax(int32_t *ids) const;
    void verify_logits_to_host(int row, float *out) const;
    void commit_verify(int n_accept);

    // For the server (tools/g9-server-solo.inc). read: at most `chunk` tokens, the last one's logits when asked for.
    // The KV rows are append-only and the rest is state_regions(): with those put back as they were after `seq`,
    // resume(seq) goes on from there.
    void read(const int32_t *tokens, int n, bool logits);
    void resume(const int32_t *seq, size_t n) { spec_.resume(seq, n); }
    int n_past() const { return spec_.n_past(); }
    std::vector<StateRegion> state_regions() const;
    hipStream_t stream() const;
    void sync() const;

    int n_stages() const;
    std::vector<int> devices() const;
    std::vector<int> cuts() const;
    bool graphs_enabled() const;
    int graph_captures() const;
    int64_t graph_replays() const;
    CascadeKvType kv_type() const;
    bool host_embed() const;
    bool host_state_bak() const;
    int eff_chunk() const;

    // VRAM fit check: accounts for G9_SPLIT or auto-split across multiple GPUs when single card cannot fit.
    static FitPlan fit(const GGUFFile &, const ModelConfig &, bool card = true);
    static FitCards fit_cards(const GGUFFile &, const ModelConfig &, bool card = true);
    int n_vocab() const { return CASCADE_N_VOCAB; }
};

#endif // G9_CASCADE_HOST_ONLY

} // namespace g9
