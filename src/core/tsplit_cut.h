// The tensor split's cut (G9_TSPLIT=a,b[,...]; qwen3.8-27b/tsplit.inc): a rank's narrower config and which part of each
// tensor it loads, over n_ranks cards (2 unless said). Shared by the loader (Qwen35's constructor) and the fit check
// (fit.cpp), so the fit check sizes a card with the same cut the loader makes.
// Fewer KV heads than ranks (n_ranks a multiple of them): neighbouring ranks each hold a copy of one KV head
// (TensorSlice::rep), the one all of their q heads read.
#pragma once
#include <cstdlib>
#include <stdexcept>
#include <string>
#include "cards.h"
#include "config.h"
#include "gguf_file.h"
#ifndef G9_CUT_HOST_ONLY   // tests/test_ncard_slice.cpp: the cut alone, without HIP
#include "model.h"
#endif

namespace g9 {

inline void check_ranks(int n_ranks) {
    if (n_ranks < 2 || n_ranks > G9_MAX_CARDS)
        throw std::runtime_error("split over " + std::to_string(n_ranks) + " cards: want 2 to " + std::to_string(G9_MAX_CARDS));
}

// "half " / "1/4 ": a rank's share, for the messages
inline std::string rank_share(int n_ranks) { return n_ranks == 2 ? "half " : "1/" + std::to_string(n_ranks) + " "; }

// ranks that hold a copy of the same KV head: 1 unless there are fewer KV heads than ranks
inline int kv_rep(int n_head_kv, int n_ranks) {
    return n_head_kv > 0 && n_head_kv < n_ranks && n_ranks % n_head_kv == 0 ? n_ranks / n_head_kv : 1;
}

// a rank's KV heads: its share, or 1 copied head; false when neither divides
inline bool kv_share(int & n_head_kv, int n_ranks) {
    if (n_head_kv % n_ranks == 0) n_head_kv /= n_ranks;
    else if (kv_rep(n_head_kv, n_ranks) > 1) n_head_kv = 1;
    else return false;
    return true;
}

// a rank's config; throws when a dimension does not divide
inline QwenConfig ts_config(const QwenConfig & c0, int n_ranks = 2) {
    check_ranks(n_ranks);
    QwenConfig c = c0;
    auto fail = [&](int v, const char * what) {
        throw std::runtime_error(n_ranks == 2 ? std::string("tensor split: odd ") + what + " (" + std::to_string(v) + ")"
                                              : std::string("tensor split: ") + what + " (" + std::to_string(v) + ") does not divide over " +
                                                    std::to_string(n_ranks) + " cards");
    };
    auto share = [&](int & v, const char * what) {
        if (v % n_ranks) fail(v, what);
        v /= n_ranks;
    };
    share(c.n_head, "attention head count");
    if (!kv_share(c.n_head_kv, n_ranks)) fail(c.n_head_kv, "KV head count");
    share(c.ssm_k_heads, "GDN k head count");
    share(c.ssm_v_heads, "GDN v head count");
    share(c.ssm_inner, "GDN inner size");
    share(c.n_ff, "feed-forward width");
    if (c.moe) {
        share(c.expert_ff, "expert width");
        share(c.shexp_ff, "shared expert width");
        if (c.expert_ff % 256 || c.shexp_ff % 256) throw std::runtime_error("tensor split: " + rank_share(n_ranks) + "expert width % 256");
    } else if (c.n_ff % 256) throw std::runtime_error("tensor split: " + rank_share(n_ranks) + "feed-forward width % 256");
    if (c.n_head < 1 || c.n_head_kv < 1) throw std::runtime_error("tensor split: no attention head left");
    return c;
}

// the row split's config of a rank (G9_RSPLIT=a,b[,...]): its share of the attention and GDN heads (each with its own KV rows and state), the rest whole
inline QwenConfig rs_config(const QwenConfig & c0, int n_ranks = 2) {
    check_ranks(n_ranks);
    QwenConfig c = c0;
    bool ok = kv_share(c.n_head_kv, n_ranks);
    for (int * v : {&c.n_head, &c.ssm_k_heads, &c.ssm_v_heads, &c.ssm_inner}) {
        ok = ok && *v % n_ranks == 0;
        *v /= n_ranks;
    }
    if (!ok) throw std::runtime_error(n_ranks == 2 ? "row split: an odd head count" : "row split: a head count that does not divide over " +
                                                                                          std::to_string(n_ranks) + " cards");
    return c;
}

// G9_TS_LM (default 1): split output.weight evenly across the cards of G9_TSPLIT
// (Qwen3.8-27B on two cards: halves lm_head HBM2 read & frees 644 MiB on card 0)
inline bool ts_lm_on() {
    const char * e = getenv("G9_TS_LM");
    return !(e && *e && atoi(e) == 0);
}

// Sharded output.weight requires an exact 64-row (v4 row-group) aligned slice per rank.
inline bool ts_lm_div(int64_t n_vocab, int n_ranks) {
    return n_ranks >= 2 && n_ranks <= G9_MAX_CARDS && n_vocab > 0 && (n_vocab % (64 * (int64_t) n_ranks) == 0);
}

inline bool ts_lm_active(int64_t n_vocab, int n_ranks, bool tied) {
    return !tied && ts_lm_on() && ts_lm_div(n_vocab, n_ranks);
}

// the cut of tensor t (full config c): dim 1 rows, dim 0 row elements; every `chunk` of them is cut in n_ranks. dim -1: mirrored
inline TensorSlice ts_slice(const QwenConfig & c, const TensorInfo & t, int n_ranks = 2) {
    if (t.name == "output.weight" && ts_lm_on() && ts_lm_div(c.n_vocab, n_ranks) && t.ne[1] == c.n_vocab)
        return {1, c.n_vocab, true, true};
    if (t.name.rfind("blk.", 0) != 0) return {};
    const size_t dot = t.name.find('.', 4);
    if (dot == std::string::npos) return {};
    const int il = std::stoi(t.name.substr(4));
    const std::string n = t.name.substr(dot + 1);
    const int64_t hd = c.head_dim, kd = c.key_dim(), hk = c.ssm_k_heads;
    if (n == "attn_q.weight") return {1, 2 * c.n_head * hd};
    if (n == "attn_k.weight" || n == "attn_v.weight") return {1, c.n_head_kv * hd, false, false, kv_rep(c.n_head_kv, n_ranks)};
    if (n == "attn_output.weight") return {0, c.n_head * hd};
    if (c.is_recr[il]) {
        if (n == "attn_qkv_gate.weight" || n == "attn_qkv.weight" || n == "attn_gate.weight" || n == "ssm_conv1d.weight") return {1, kd};
        if (n == "ssm_beta_alpha.weight" || n == "ssm_beta.weight" || n == "ssm_alpha.weight") return {1, hk};
        if (n == "ssm_dt.bias" || n == "ssm_a") return {0, hk};
        if (n == "ssm_out.weight") return {0, kd};
    }
    for (const char * s : {"ffn_gate.weight", "ffn_up.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_gate_shexp.weight",
                           "ffn_up_shexp.weight"})
        if (n == s) return {1, t.ne[1]};
    if (n == "ffn_gate_up_exps.weight") return {1, c.expert_ff};
    for (const char * s : {"ffn_down.weight", "ffn_down_exps.weight", "ffn_down_shexp.weight"})
        if (n == s) return {0, t.ne[0]};
    return {};
}

// ---- Muse Glimmer (glimmer.hip, G9_TSPLIT=a,b[,...]): of n ranks, rank r keeps q heads [r H / n, (r + 1) H / n) with their
// kv heads (H / Hkv q heads a kv head, so the parts line up), its heads' columns of attn_output, 1 / n of the FFN hidden
// width (gate / up rows, down columns). Norms mirrored; the lm head cut too, or on rank 0 only (glimmer_skip).
inline GlimmerConfig glimmer_ts_config(const GlimmerConfig & c0, int n_ranks = 2) {
    check_ranks(n_ranks);
    GlimmerConfig c = c0;
    if (!kv_share(c.n_head_kv, n_ranks) || c.n_head % n_ranks)
        throw std::runtime_error("tensor split: " + (n_ranks == 2 ? std::string("odd head count (") : "head count does not divide over " + std::to_string(n_ranks) + " cards (") +
                                 std::to_string(c0.n_head) + " q / " + std::to_string(c0.n_head_kv) + " kv)");
    c.n_head /= n_ranks;
    if (c.n_ff % (256 * n_ranks)) throw std::runtime_error("tensor split: " + rank_share(n_ranks) + "feed-forward width % 256");
    c.n_ff /= n_ranks;
    return c;
}

// G9_GL_TS_LM (default 1): split output.weight evenly across the cards of G9_TSPLIT (two: halves lm_head time & frees 378 MB on card 0)
inline bool glimmer_ts_lm_on() {
    static const bool v = !(getenv("G9_GL_TS_LM") && atoi(getenv("G9_GL_TS_LM")) == 0);
    return v;
}

inline TensorSlice glimmer_ts_slice(const GlimmerConfig & c, const TensorInfo & t, int n_ranks = 2) {
    if (t.name == "output.weight" && glimmer_ts_lm_on() && c.n_vocab % n_ranks == 0) return {1, c.n_vocab};
    if (t.name.rfind("blk.", 0) != 0) return {};
    const size_t dot = t.name.find('.', 4);
    if (dot == std::string::npos) return {};
    const std::string n = t.name.substr(dot + 1);
    const int64_t hq = (int64_t) c.n_head * c.head_dim, hk = (int64_t) c.n_head_kv * c.head_dim;
    if (n == "attn_q.weight" || n == "attn_gate.weight") return {1, hq};
    if (n == "attn_k.weight" || n == "attn_v.weight") return {1, hk, false, false, kv_rep(c.n_head_kv, n_ranks)};
    if (n == "attn_output.weight") return {0, hq};
    if (n == "ffn_gate.weight" || n == "ffn_up.weight") return {1, t.ne[1]};
    if (n == "ffn_down.weight") return {0, t.ne[0]};
    return {};
}

// a tensor a Glimmer rank does not upload: the token embedding (host lookup; tied: also the lm head, rank 0 only) and, on
// the ranks past 0, the lm head (unless split across all ranks). rank -1: one card
inline bool glimmer_skip(const TensorInfo & t, int rank, bool tied, int n_ranks = 2) {
    if (t.name == "token_embd.weight") return !tied || rank > 0;
    if (t.name == "output.weight") return rank > 0 && (!glimmer_ts_lm_on() || t.ne[1] % n_ranks != 0);
    return false;
}

} // namespace g9
