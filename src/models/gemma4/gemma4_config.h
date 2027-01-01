#pragma once
#include "cards.h"
#include "gguf_file.h"
#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace g9 {

// Gemma 4 with experts (arch "gemma4", 26B-A4B). llama.cpp src/models/gemma4.cpp is the reference.
//   x = embd * sqrt(n_embd)
//   per layer: a = attn(rms(x) * attn_norm)      q / k: per-head rms * weight, then RoPE; v: per-head rms without a weight;
//                                                softmax(q k) v, no scale. Sliding layers: heads of head_dim_swa, a window of
//                                                n_swa keys. Global layers: heads of head_dim, RoPE divided by rope_freqs
//              r = x + rms(a) * post_attention_norm
//              d = down(gelu(gate . n) * (up . n)), n = rms(r) * ffn_norm
//              e = sum over the top n_expert_used of w_i * scale_i * expert_i(rms(r) * pre_ffw_norm_2)
//                  w: softmax(gate_inp . (rms(r) / sqrt(n_embd) * gate_inp_scale)), renormalised over the chosen
//              x = (r + rms(rms(d) * post_ffw_norm_1 + rms(e) * post_ffw_norm_2) * post_ffw_norm) * layer_output_scale
//   logits = softcap * tanh((embd . rms(x) * output_norm) / softcap)
struct Gemma4Config {
    int n_layer = 0, n_embd = 0, n_vocab = 0, n_ctx_train = 0;
    int n_head = 0, head_dim = 0, head_dim_swa = 0, n_swa = 0;
    int n_ff = 0, n_expert = 0, n_expert_used = 0, expert_ff = 0;
    float eps = 0, softcap = 0, rope_base = 0, rope_base_swa = 0;
    std::vector<int> n_head_kv;     // per layer
    std::vector<bool> is_swa;       // per layer
    int hd(int i) const { return is_swa[i] ? head_dim_swa : head_dim; }
    int kv_width(int i) const { return n_head_kv[i] * hd(i); }   // the k (and v) values a token has in layer i
    int max_q() const {
        int m = 0;
        for (int i = 0; i < n_layer; ++i) m = std::max(m, n_head * hd(i));
        return m;
    }
    int max_kv() const {
        int m = 0;
        for (int i = 0; i < n_layer; ++i) m = std::max(m, kv_width(i));
        return m;
    }
    size_t global_row_bytes() const {    // fp16 K + V of a token, all global layers: the part that grows with the context
        size_t n = 0;
        for (int i = 0; i < n_layer; ++i) if (!is_swa[i]) n += (size_t) kv_width(i) * 2 * 2;
        return n;
    }
    size_t sliding_row_bytes() const {   // the same of the sliding layers, kept for a window only
        size_t n = 0;
        for (int i = 0; i < n_layer; ++i) if (is_swa[i]) n += (size_t) kv_width(i) * 2 * 2;
        return n;
    }
    std::string summary() const;
};

Gemma4Config load_gemma4_config(const GGUFFile & f);   // throws on a shape the engine has no kernels for

// ---- Global KV cache precision (G9_G4_KV / G9_KV: f16, q8_0, rotor4; default f16) ----
enum class Gemma4KvMode : int { F16 = 0, Q8_0 = 1, ROTOR4 = 2 };

constexpr int GEMMA4_KV_GROUP  = 64;    // dims per quantisation group (512 / 64 = 8 groups)
constexpr int GEMMA4_KV_SINK   = 4;     // fp16 window: first n_sink tokens
constexpr int GEMMA4_KV_RECENT = 64;    // fp16 window: last n_recent tokens
constexpr int GEMMA4_KV_RING   = 128;   // fp16 recent ring capacity (>= n_recent + Gemma4::few for keep() rollback)

constexpr size_t gemma4_kv_row_bytes(Gemma4KvMode m, int hd) {
    return m == Gemma4KvMode::F16  ? (size_t) hd * 2
         : m == Gemma4KvMode::Q8_0 ? (size_t) hd + (size_t) (hd / GEMMA4_KV_GROUP) * 4
                                   : (size_t) (hd / 2) + (size_t) (hd / GEMMA4_KV_GROUP) * 4;
}

inline Gemma4KvMode gemma4_parse_kv_mode(const char * s) {
    if (!s || !*s) return Gemma4KvMode::F16;
    std::string v(s);
    for (char & ch : v) ch = (char) std::tolower((unsigned char) ch);
    if (v == "f16" || v == "fp16") return Gemma4KvMode::F16;
    if (v == "q8_0" || v == "q8") return Gemma4KvMode::Q8_0;
    if (v == "rotor4" || v == "q4" || v == "r4") return Gemma4KvMode::ROTOR4;
    throw std::runtime_error("gemma4: unsupported G9_KV=\"" + std::string(s) + "\" (want f16, q8_0 or rotor4)");
}

inline Gemma4KvMode gemma4_kv_mode_from_env() {
    if (const char * e = getenv("G9_G4_KV"); e && *e) return gemma4_parse_kv_mode(e);
    if (const char * e = getenv("G9_KV"); e && *e) return gemma4_parse_kv_mode(e);
    return Gemma4KvMode::F16;
}

inline const char * gemma4_kv_mode_name(Gemma4KvMode m) {
    switch (m) {
        case Gemma4KvMode::F16:    return "f16";
        case Gemma4KvMode::Q8_0:   return "q8_0";
        case Gemma4KvMode::ROTOR4: return "rotor4";
    }
    return "f16";
}

// ---- Feature switches (env vars, host-testable) ----
inline bool gemma4_env_flag(const char * name, bool def) {
    const char * e = getenv(name);
    return (e && *e) ? atoi(e) != 0 : def;
}
inline bool gemma4_scratch_alias_on() { return gemma4_env_flag("G9_G4_SCRATCH_ALIAS", true); }
inline bool gemma4_rs_lm_on()         { return gemma4_env_flag("G9_G4_RS_LM", true); }
inline bool gemma4_rs_skip_exp_on()   { return gemma4_env_flag("G9_G4_RS_SKIP_EXP", true); }
inline bool gemma4_auto_rsplit_on()   { return gemma4_env_flag("G9_G4_AUTO_RSPLIT", true); }
inline bool gemma4_q51_pk16_on() {
#ifdef G9_GFX900
    return gemma4_env_flag("G9_G4_Q51_PK16", true);
#else
    return gemma4_env_flag("G9_G4_Q51_PK16", false);
#endif
}

// ---- Dual-card tensor-split plan (G9_RSPLIT=0,1) ----
// Shared by Gemma4::Engine, Gemma4::fit_cards(), and host unit tests (tests/test_gemma4_rsplit.cpp).
struct Gemma4Shard {
    int rank = 0;
    int n_ranks = 1;
    int n_head = 0;                    // local Q heads per layer
    std::vector<int> n_head_kv;        // local KV heads used by this rank's attention
    std::vector<int> store_head_kv;    // KV heads computed & stored by this rank (rank 0 keeps full last SWA/global KV when drafting)
    std::vector<bool> kv_replicated;   // true if this rank stores all c.n_head_kv[i] heads for layer i
    int ff_off = 0, ff_n = 0;          // dense FFN slice [ff_off, ff_off + ff_n), aligned to max(64, ffn_down_blck)
    bool ff_sharded = false;           // true when dense FFN is split across ranks
    int exp_lo = 0, exp_hi = 0;        // routed expert ID range [exp_lo, exp_hi) owned by this rank
    bool lm_sharded = false;           // true when vocab head rows are split 50/50 across ranks (64-row aligned)
    int v_off = 0, v_loc = 0;          // vocab slice [v_off, v_off + v_loc) owned by this rank
    bool has_draft = false;            // true on rank 0 when an MTP drafter is attached

    int n_exp_local() const { return exp_hi - exp_lo; }
    int max_q(const Gemma4Config & c) const {
        int m = 0;
        for (int i = 0; i < c.n_layer; ++i) m = std::max(m, n_head * c.hd(i));
        return m;
    }
    int max_kv_store(const Gemma4Config & c) const {
        int m = 0;
        for (int i = 0; i < c.n_layer; ++i) m = std::max(m, kv_store_width(c, i));
        return m;
    }
    int kv_store_width(const Gemma4Config & c, int i) const { return store_head_kv[i] * c.hd(i); }
    int cache_width(const Gemma4Config & c, int i) const { return kv_store_width(c, i) + (c.is_swa[i] ? 0 : 64); }
    size_t sliding_row_bytes(const Gemma4Config & c) const {
        size_t n = 0;
        for (int i = 0; i < c.n_layer; ++i) if (c.is_swa[i]) n += (size_t) kv_store_width(c, i) * 2 * 2;
        return n;
    }
    size_t global_row_bytes(const Gemma4Config & c, Gemma4KvMode mode) const {
        size_t n = 0;
        for (int i = 0; i < c.n_layer; ++i) {
            if (c.is_swa[i]) continue;
            if (mode == Gemma4KvMode::F16) n += (size_t) cache_width(c, i) * 2 * 2;
            else n += (size_t) store_head_kv[i] * gemma4_kv_row_bytes(mode, c.hd(i)) * 2;
        }
        return n;
    }
    size_t global_window_bytes(const Gemma4Config & c, Gemma4KvMode mode) const {
        if (mode == Gemma4KvMode::F16) return 0;
        size_t n = 0;
        for (int i = 0; i < c.n_layer; ++i) {
            if (c.is_swa[i]) continue;
            n += (size_t) (GEMMA4_KV_SINK + GEMMA4_KV_RING) * (size_t) kv_store_width(c, i) * 2 * 2;
        }
        return n;
    }
};

inline Gemma4Shard gemma4_make_shard(const Gemma4Config & c, int rank, int n_ranks, int ffn_down_blck = 32,
                                     bool has_draft = false, bool lm_shard_enable = true) {
    if (n_ranks != 1 && n_ranks != 2) throw std::runtime_error("gemma4: only 1 or 2 ranks supported");
    if (rank < 0 || rank >= n_ranks) throw std::runtime_error("gemma4: rank out of range");
    Gemma4Shard sh;
    sh.rank = rank;
    sh.n_ranks = n_ranks;
    sh.has_draft = has_draft && (rank == 0);
    if (n_ranks == 1) {
        sh.n_head = c.n_head;
        sh.n_head_kv = c.n_head_kv;
        sh.store_head_kv = c.n_head_kv;
        sh.kv_replicated.assign(c.n_layer, true);
        sh.ff_off = 0;
        sh.ff_n = c.n_ff;
        sh.ff_sharded = false;
        sh.exp_lo = 0;
        sh.exp_hi = c.n_expert;
        sh.lm_sharded = false;
        sh.v_off = 0;
        sh.v_loc = c.n_vocab;
        return sh;
    }

    if (c.n_head % 2 != 0) throw std::runtime_error("gemma4: G9_RSPLIT requires even attention head count");
    if (c.n_expert % 2 != 0) throw std::runtime_error("gemma4: G9_RSPLIT requires even expert count");
    sh.n_head = c.n_head / 2;
    sh.n_head_kv.resize(c.n_layer);
    sh.store_head_kv.resize(c.n_layer);
    sh.kv_replicated.resize(c.n_layer);
    for (int i = 0; i < c.n_layer; ++i) {
        const int kh = c.n_head_kv[i];
        const bool can_split_kv = (kh >= 2 && kh % 2 == 0);
        const bool keep_full_for_draft = sh.has_draft && (i == c.n_layer - 2 || i == c.n_layer - 1);
        sh.n_head_kv[i] = can_split_kv ? (kh / 2) : kh;
        if (!can_split_kv || keep_full_for_draft) {
            sh.store_head_kv[i] = kh;
            sh.kv_replicated[i] = true;
        } else {
            sh.store_head_kv[i] = kh / 2;
            sh.kv_replicated[i] = false;
        }
    }

    const int unit = std::max(64, std::max(1, ffn_down_blck));
    if (c.n_ff % unit == 0 && (c.n_ff / unit) >= 2) {
        const int units = c.n_ff / unit;
        const int u0 = units / 2;
        const int u1 = units - u0;
        sh.ff_off = (rank == 0) ? 0 : (u0 * unit);
        sh.ff_n = (rank == 0) ? (u0 * unit) : (u1 * unit);
        sh.ff_sharded = true;
    } else {
        sh.ff_off = 0;
        sh.ff_n = c.n_ff;
        sh.ff_sharded = false;
    }

    const int half_exp = c.n_expert / 2;
    sh.exp_lo = rank * half_exp;
    sh.exp_hi = (rank + 1) * half_exp;

    if (lm_shard_enable && c.n_vocab > 0 && (c.n_vocab % (64 * 2) == 0)) {
        sh.lm_sharded = true;
        sh.v_loc = c.n_vocab / 2;
        sh.v_off = rank * sh.v_loc;
    } else {
        sh.lm_sharded = false;
        sh.v_off = 0;
        sh.v_loc = (rank == 0) ? c.n_vocab : 0;
    }
    return sh;
}

// Decides which cards Gemma4 uses: explicit G9_RSPLIT=a,b (or single card G9_RSPLIT=a), or auto-split to {0,1} when
// single_fits is false, dual_fits is true, n_dev >= 2, and allow_auto is true.
inline std::vector<int> gemma4_plan_devs(const char * env_rsplit, int n_dev, bool single_fits, bool dual_fits,
                                         bool allow_auto = true, bool allow_dup = false) {
    if (env_rsplit && *env_rsplit) {
        if (std::strchr(env_rsplit, ',')) {
            const std::vector<int> devs = parse_card_list("G9_RSPLIT", env_rsplit, n_dev, allow_dup);
            if (devs.size() != 2)
                throw std::runtime_error("gemma4: G9_RSPLIT supports 2 cards (e.g. G9_RSPLIT=0,1), got " + std::to_string(devs.size()));
            return devs;
        }
        const std::vector<int> one = parse_int_list("G9_RSPLIT", env_rsplit, env_rsplit, "card number");
        check_cards("G9_RSPLIT", env_rsplit, one, n_dev, allow_dup);
        return one;
    }
    if (!single_fits && allow_auto && n_dev >= 2 && dual_fits) return {0, 1};
    return {0};
}

// ---- Phase-aliased Scratch layout (pure host math, shared by Gemma4::Engine and host tests) ----
struct Gemma4ScratchLayout {
    size_t n = 0;
    size_t unaliased_n = 0;
    size_t phase_base = 0;
    size_t phase_attn = 0, phase_ffn = 0, phase_moe = 0;
    bool aliased = true;
    int P_loc = 0;

    // Persistent across layer phases
    size_t logits = 0, hidden = 0, topv = 0, topi = 0;
    size_t x = 0, r = 0, t = 0, route = 0, dense = 0;
    size_t next = 0, moe = 0, qx = 0;
    size_t probs = 0, ids = 0, weights = 0;
    size_t local_ids = 0, safe_ids = 0, local_weights = 0;

    // Phase 1: Attention
    size_t q = 0, qn = 0, k = 0, v = 0, ao = 0, part = 0;
    // Phase 2: Dense FFN
    size_t gate = 0, up = 0, h = 0;
    // Phase 3: Routed MoE (sub-phase 3a: gx + gu; sub-phase 3b: eo, aliasing 3a when aliased)
    size_t perm = 0, src = 0, i0 = 0, i1 = 0, total = 0, qh = 0;
    size_t gx = 0, gu = 0, eo = 0;

    // Byte sizes (for unit test non-overlap proofs)
    size_t sz_logits = 0, sz_hidden = 0, sz_topv = 0, sz_topi = 0;
    size_t sz_x = 0, sz_r = 0, sz_t = 0, sz_route = 0, sz_dense = 0;
    size_t sz_next = 0, sz_moe = 0, sz_qx = 0;
    size_t sz_probs = 0, sz_ids = 0, sz_weights = 0;
    size_t sz_local_ids = 0, sz_safe_ids = 0, sz_local_weights = 0;
    size_t sz_q = 0, sz_qn = 0, sz_k = 0, sz_v = 0, sz_ao = 0, sz_part = 0;
    size_t sz_gate = 0, sz_up = 0, sz_h = 0;
    size_t sz_perm = 0, sz_src = 0, sz_i0 = 0, sz_i1 = 0, sz_total = 0, sz_qh = 0;
    size_t sz_gx = 0, sz_gu = 0, sz_eo = 0;

    static int top_blocks(int nv) { return nv > 0 ? (nv + 4095) / 4096 : 0; }
    static size_t q8_bytes_for(int64_t K) { return (size_t) (K / 32) * 36; }
    static size_t align256(size_t b) { return (b + 255) & ~size_t(255); }

    Gemma4ScratchLayout() = default;
    Gemma4ScratchLayout(const Gemma4Config & c, const Gemma4Shard & sh, bool alias,
                        int chunk = 1024, int narrow = 16, int few = 8,
                        int parts_swa = 16, int parts_full = 256, int pad = 8)
        : aliased(alias) {
        const size_t E = (size_t) c.n_embd;
        const size_t F = (size_t) sh.ff_n;
        const size_t X = (size_t) c.expert_ff;
        const size_t Q = (size_t) sh.max_q(c);
        const size_t K = (size_t) sh.max_kv_store(c);
        const size_t C = (size_t) chunk;
        const int TOP = c.n_expert_used > 0 ? c.n_expert_used : 8;
        const int EXP = c.n_expert > 0 ? c.n_expert : 128;
        P_loc = chunk * TOP + sh.n_exp_local() * (pad - 1);
        const size_t P = (size_t) P_loc;

        size_t cur = 0;
        auto alloc_at = [](size_t & cursor, size_t bytes, size_t & out_sz) -> size_t {
            out_sz = bytes;
            const size_t at = cursor;
            cursor += align256(bytes);
            return at;
        };

        logits        = alloc_at(cur, (size_t) few * (size_t) sh.v_loc * 4, sz_logits);
        hidden        = alloc_at(cur, (size_t) narrow * E * 4, sz_hidden);
        const int top_v_n = std::max(sh.v_loc, sh.has_draft ? c.n_vocab : 0);
        const size_t top_cap = top_v_n > 0 ? (size_t) few * (size_t) (top_blocks(top_v_n) + 2) * 64 * 4 : 0;
        topv          = alloc_at(cur, top_cap, sz_topv);
        topi          = alloc_at(cur, top_cap, sz_topi);
        x             = alloc_at(cur, C * E * 4, sz_x);
        r             = alloc_at(cur, C * E * 4, sz_r);
        t             = alloc_at(cur, C * E * 4, sz_t);
        route         = alloc_at(cur, C * E * 4, sz_route);
        dense         = alloc_at(cur, (sh.n_ranks > 1 ? 2 : 1) * C * E * 4, sz_dense);
        next          = alloc_at(cur, C * q8_bytes_for(E), sz_next);
        moe           = alloc_at(cur, C * q8_bytes_for(E), sz_moe);
        qx            = alloc_at(cur, C * q8_bytes_for((int64_t) std::max({E, Q, F})), sz_qx);
        probs         = alloc_at(cur, C * (size_t) EXP * 4, sz_probs);
        ids           = alloc_at(cur, C * (size_t) TOP * 4, sz_ids);
        weights       = alloc_at(cur, C * (size_t) TOP * 4, sz_weights);
        local_ids     = alloc_at(cur, sh.n_ranks > 1 ? (size_t) few * (size_t) TOP * 4 : 0, sz_local_ids);
        safe_ids      = alloc_at(cur, sh.n_ranks > 1 ? (size_t) few * (size_t) TOP * 4 : 0, sz_safe_ids);
        local_weights = alloc_at(cur, sh.n_ranks > 1 ? (size_t) few * (size_t) TOP * 4 : 0, sz_local_weights);

        phase_base = cur;

        const size_t part_heads = std::max((size_t) narrow * (size_t) sh.n_head, sh.has_draft ? (size_t) c.n_head : (size_t) 0);
        const size_t part_bytes = part_heads * std::max((size_t) parts_swa * (256 + 64), (size_t) parts_full * (512 + 64)) * 4;

        if (alias) {
            size_t c1 = phase_base;
            q    = alloc_at(c1, C * Q * 4, sz_q);
            qn   = alloc_at(c1, C * Q * 4, sz_qn);
            k    = alloc_at(c1, C * K * 4, sz_k);
            v    = alloc_at(c1, C * K * 4, sz_v);
            ao   = alloc_at(c1, C * Q * 4, sz_ao);
            part = alloc_at(c1, part_bytes, sz_part);
            phase_attn = c1 - phase_base;

            size_t c2 = phase_base;
            gate = alloc_at(c2, C * F * 4, sz_gate);
            up   = alloc_at(c2, C * F * 4, sz_up);
            h    = alloc_at(c2, C * F * 4, sz_h);
            phase_ffn = c2 - phase_base;

            size_t c3 = phase_base;
            perm  = alloc_at(c3, C * (size_t) TOP * 4, sz_perm);
            src   = alloc_at(c3, P * 4, sz_src);
            i0    = alloc_at(c3, P * 8, sz_i0);
            i1    = alloc_at(c3, P * 8, sz_i1);
            total = alloc_at(c3, 12, sz_total);
            qh    = alloc_at(c3, P * q8_bytes_for((int64_t) X), sz_qh);
            const size_t sub_base = c3;
            size_t c3a = sub_base;
            gx    = alloc_at(c3a, P * q8_bytes_for((int64_t) E), sz_gx);
            gu    = alloc_at(c3a, P * 2 * X * 4, sz_gu);
            size_t c3b = sub_base;
            eo    = alloc_at(c3b, P * E * 4, sz_eo);
            phase_moe = std::max(c3a, c3b) - phase_base;

            n = phase_base + std::max({phase_attn, phase_ffn, phase_moe});
            unaliased_n = phase_base + phase_attn + phase_ffn +
                          (sub_base - phase_base) + (c3a - sub_base) + (c3b - sub_base);
        } else {
            size_t cs = phase_base;
            const size_t s1 = cs;
            q    = alloc_at(cs, C * Q * 4, sz_q);
            qn   = alloc_at(cs, C * Q * 4, sz_qn);
            k    = alloc_at(cs, C * K * 4, sz_k);
            v    = alloc_at(cs, C * K * 4, sz_v);
            ao   = alloc_at(cs, C * Q * 4, sz_ao);
            part = alloc_at(cs, part_bytes, sz_part);
            phase_attn = cs - s1;

            const size_t s2 = cs;
            gate = alloc_at(cs, C * F * 4, sz_gate);
            up   = alloc_at(cs, C * F * 4, sz_up);
            h    = alloc_at(cs, C * F * 4, sz_h);
            phase_ffn = cs - s2;

            const size_t s3 = cs;
            perm  = alloc_at(cs, C * (size_t) TOP * 4, sz_perm);
            src   = alloc_at(cs, P * 4, sz_src);
            i0    = alloc_at(cs, P * 8, sz_i0);
            i1    = alloc_at(cs, P * 8, sz_i1);
            total = alloc_at(cs, 12, sz_total);
            qh    = alloc_at(cs, P * q8_bytes_for((int64_t) X), sz_qh);
            gx    = alloc_at(cs, P * q8_bytes_for((int64_t) E), sz_gx);
            gu    = alloc_at(cs, P * 2 * X * 4, sz_gu);
            eo    = alloc_at(cs, P * E * 4, sz_eo);
            phase_moe = cs - s3;

            n = cs;
            unaliased_n = cs;
        }
    }
};

} // namespace g9
