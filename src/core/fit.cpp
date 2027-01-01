#include "fit.h"
#include "flint.h"
#include "device.h"
#include "exp_cache.h"
#include "mv.h"
#include "nemochonk.h"
#include "nemo_stage_budget.h"
#include "tsplit_cut.h"
#include "../models/muse-glimmer/dflash2.h"   // by path: a bare "dflash2.h" is Qwen4's
#ifdef G9_GFX900
#include "mv_gfx900.h"
#endif
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace g9 {

static constexpr size_t MB = 1u << 20;
static constexpr int CHUNK = 1024;               // QwenOptions::prefill_chunk default
static constexpr size_t SPARE = 512 * MB;        // safety margin (measured peak: weights + KV + ~2.1 GB at chunk 1024)
static constexpr size_t MISC = 384 * MB;         // logits, split-K partials, top-k, rocBLAS workspace

static double gb(size_t b) { return b / 1e9; }

// audit 2 (split) switches: 0 gives 2.1.2's behaviour
static bool fit_sw(const char * name, bool def) { const char * e = getenv(name); return e && *e ? atoi(e) != 0 : def; }

// FlashAttention-2 prefill (k_attn_fa2 in gemm.hip): default ON on gfx900 for head_dim == 256 (0 bytes S+P workspace)
static bool fit_pf_fa2_on(const QwenConfig & c) {
    if (c.head_dim != 256) return false;
    if (const char * e = getenv("G9_PF_FA2"); e && *e) return atoi(e) != 0;
#ifdef G9_GFX900
    return true;
#else
    return false;
#endif
}

// Muse Glimmer FlashAttention-2 prefill: active unless G9_GL_ATTN_PF_OLD=1 or G9_GL_FA=0 (0 bytes S+P workspace)
static bool fit_gl_fa2_on() {
    if (const char * old = getenv("G9_GL_ATTN_PF_OLD"); old && *old && atoi(old) != 0) return false;
    if (const char * fa = getenv("G9_GL_FA"); fa && *fa) return atoi(fa) != 0;
    return true;
}

size_t FitPlan::need(int n_ctx, int n_slots) const {
    return weights + fixed + (size_t) n_ctx * per_token_all + (size_t) n_slots * (per_slot + (size_t) n_ctx * per_token);
}

int FitPlan::max_ctx(int n_slots) const {
    const size_t base = weights + fixed + (size_t) n_slots * per_slot;
    if (base >= free) return 0;
    const size_t per = per_token_all + (size_t) n_slots * per_token;
    return (int) std::min<size_t>(((free - base) / per) / 1024 * 1024, 1 << 22);
}

static size_t mat_bytes(const TensorInfo & t) {
    size_t b;
    const ggml_type raw = gdn_ab_raw(t.type, t.name, t.ne[1], t.ne[2] * t.ne[3]);   // as Weights::load
    if (raw != GGML_TYPE_COUNT && t.n_dims >= 2) b = row_layout(raw, t.ne[0], t.ne[1], 1).bytes;
    else if (t.n_dims >= 2 && t.name.find("ssm_conv1d") == std::string::npos) b = pick_layout(t.type, t.ne[0], t.ne[1], t.ne[2] * t.ne[3]).bytes;
    else b = (size_t) t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3] * 4;
    return ((b + 255) & ~(size_t) 255) + 256;
}

FitPlan fit_qwen(const GGUFFile & f, const QwenConfig & c, bool load_mtp, bool kv_q8, int ckpt_per_slot, const std::string & mtp_path) {
    return fit_qwen_part(f, c, load_mtp, kv_q8, ckpt_per_slot, mtp_path, 0, c.n_layer, true, -1);
}

FitPlan fit_qwen_part(const GGUFFile & f, const QwenConfig & c, bool load_mtp, bool kv_q8, int ckpt_per_slot, const std::string & mtp_path,
                      int lo, int hi, bool head, int dev) {
    FitPlan p = fit_qwen_est(f, c, load_mtp, kv_q8, ckpt_per_slot, mtp_path, lo, hi, head);
    fit_room_gpu(dev, p);
    return p;
}

// ---- a rank's share of a split over n cards. The same cut as the loader's (tsplit_cut.h: ts_slice and glimmer_ts_slice say which
// dimension of a tensor is cut), for any n

// a rank's KV heads: 1 / n of them, or with fewer heads than ranks (n a multiple of them) a copy of one; false: neither divides
static bool cut_kv_heads(int & n_head_kv, int n) {
    if (n_head_kv % n == 0) n_head_kv /= n;
    else if (n_head_kv < n && n % n_head_kv == 0) n_head_kv = 1;
    else return false;
    return n_head_kv > 0;
}

static std::string over(int n) { return " over " + std::to_string(n) + " cards"; }

static void want_ranks(const char * split, int rank, int n) {
    if (n < 2 || n > 8 || rank >= n) throw std::runtime_error(std::string(split) + ": rank " + std::to_string(rank) + over(n) + ": want 2 to 8");
}

// the config of a rank of the tensor split (ts) or the row split (only the heads are cut, the rest is whole)
static QwenConfig rank_config(const QwenConfig & c0, int n, bool ts) {
    const std::string split = ts ? "tensor split: " : "row split: ";
    QwenConfig c = c0;
    auto cut = [&](int & v, const char * what) {
        if (v % n) throw std::runtime_error(split + what + " (" + std::to_string(v) + ") does not divide" + over(n));
        v /= n;
    };
    cut(c.n_head, "attention head count");
    if (!cut_kv_heads(c.n_head_kv, n)) throw std::runtime_error(split + "KV head count (" + std::to_string(c0.n_head_kv) + ") does not divide" + over(n));
    cut(c.ssm_k_heads, "GDN k head count");
    cut(c.ssm_v_heads, "GDN v head count");
    cut(c.ssm_inner, "GDN inner size");
    if (ts) {
        cut(c.n_ff, "feed-forward width");
        if (c.moe) { cut(c.expert_ff, "expert width"); cut(c.shexp_ff, "shared expert width"); }
        if (c.moe ? c.expert_ff % 256 || c.shexp_ff % 256 : c.n_ff % 256)
            throw std::runtime_error(split + "a card's " + (c.moe ? "expert" : "feed-forward") + " width" + over(n) + " is not a multiple of 256");
    }
    if (c.n_head < 1) throw std::runtime_error(split + "no attention head left");
    return c;
}

// the loader cuts rows of whole blocks only: `chunk` elements of a row in n parts
static void want_blocks(const TensorInfo & t, int64_t chunk, int n, const char * hint = "") {
    if (chunk % n || (chunk / n) % ggml_blck_size(t.type))
        throw std::runtime_error("weights: cannot cut " + t.name + " (" + ggml_type_name(t.type) + ")" + over(n) + ": " + std::to_string(chunk) +
                                 " weights in blocks of " + std::to_string(ggml_blck_size(t.type)) + hint);
}

// split_mode: -2 = row split (G9_RSPLIT), -1 = one card or layer split, >= 0 = rank of tensor split (G9_TSPLIT); n: the cards of a
// row or tensor split. A tensor-split rank loads 1 / n of each tensor ts_slice cuts (plus output.weight when G9_TS_LM=1). A row-split
// rank has 1 / n of the attention/GDN heads, KV rows, host-KV ring/cache and GDN state, and of output.weight, routed experts,
// attention/GDN heads, and (under G9_RS_KO / G9_RS_MTP / G9_RS_SHEXP) output projections, all-quant MTP routed experts, and shared experts.
static FitPlan fit_est(const GGUFFile & f, const QwenConfig & c0, bool load_mtp, bool kv_q8, int ckpt_per_slot, const std::string & mtp_path,
                       int lo, int hi, bool head, int split_mode, int n = 1, const VramCapCfg * vcap_override = nullptr, int chunk_override = 0) {
    FitPlan p;
    const VramCapCfg vcap = vcap_override ? *vcap_override : vram_cap_cfg();
    const bool rs = split_mode == -2;
    const int ts_rank = split_mode >= 0 ? split_mode : -1;
    if (rs || ts_rank >= 0) want_ranks(rs ? "row split" : "tensor split", ts_rank, n);
    const QwenConfig c = rs || ts_rank >= 0 ? rank_config(c0, n, !rs) : c0;
    // the parts a cut tensor is in: n, but the KV heads' when each is on several cards
    auto parts = [&](const TensorInfo & t) {
        const bool kv = t.name.find(".attn_k.weight") != std::string::npos || t.name.find(".attn_v.weight") != std::string::npos;
        return kv ? c0.n_head_kv / c.n_head_kv : n;
    };
    const char * ke = getenv("G9_RS_KO"), * fe = getenv("G9_RS_FFN_COL"), * me = getenv("G9_RS_MTP");
    const bool ko = ke ? atoi(ke) != 0 : c0.moe;
    const bool fcol = fe ? atoi(fe) != 0 : (c0.moe && c0.qwen4);
    const bool rmtp = c0.moe && c0.qwen4 && fcol && ko && (!me || atoi(me) != 0);
    auto qwen_mat_bytes = [&](const TensorInfo & t) -> size_t {
        if (c0.qwen4 && vcap.q4_router_bf16 && t.type == GGML_TYPE_F32 &&
            t.name.find(".ffn_gate_inp.weight") != std::string::npos) {
            TensorInfo b = t;
            b.type = GGML_TYPE_BF16;
            return mat_bytes(b);
        }
        return mat_bytes(t);
    };
    auto rs_cut = [&](const TensorInfo & t) -> bool {
        auto has = [&](const char * s) { return t.name.find(s) != std::string::npos; };
        if (t.name == "output.weight" || t.name == "token_embd.weight") return true;
        if (t.name.rfind("blk.", 0) != 0) return false;
        if (has(".attn_q.weight") || has(".attn_k.weight") || has(".attn_v.weight")) return true;
        if (!c0.moe && (has(".ffn_gate.weight") || has(".ffn_up.weight") || has(".ffn_down.weight"))) return true;
        const int blk_il = std::stoi(t.name.substr(4));
        if (blk_il >= c0.n_layer) {
            if (!rmtp) return false;
            if (fcol && has(".ffn_down_exps.weight")) {
                const int64_t bs = ggml_blck_size(t.type);
                if (t.ne[0] % n != 0 || (t.ne[0] / n) % bs != 0) return false;
            }
        }
        if (has(".attn_output.weight") || has(".ssm_out.weight")) return ko;
        if (has(".ffn_gate_exps.weight") || has(".ffn_up_exps.weight") || has(".ffn_down_exps.weight")) return true;
        if (vcap.rs_shexp && (has(".ffn_gate_shexp.weight") || has(".ffn_up_shexp.weight") || has(".ffn_down_shexp.weight"))) return true;
        if (has(".attn_") || has(".ssm_")) return ts_slice(c0, t).dim >= 0;
        return false;
    };
    if (rs && (c0.n_vocab % n || c0.expert_ff % n))
        throw std::runtime_error("row split: vocabulary (" + std::to_string(c0.n_vocab) + ") or expert width (" + std::to_string(c0.expert_ff) + ") does not divide" + over(n));
    auto rs_bytes = [&](const TensorInfo & t) -> size_t {   // a row-split rank's part of t
        const size_t mb = qwen_mat_bytes(t);
        if (!rs_cut(t)) return mb;
        if (fcol && t.name.find(".ffn_down_exps.weight") != std::string::npos) want_blocks(t, t.ne[0], n, " (G9_RS_FFN_COL=0 cuts its rows instead)");
        else if (const TensorSlice s = ts_slice(c0, t); s.dim == 0 && t.name.find("ffn_down") == std::string::npos) want_blocks(t, s.chunk, n);
        return mb / parts(t);
    };
    // weights: the same tensors and layouts as Weights::load in the Qwen35 constructor (layer split: blk.<lo..hi-1> here,
    // everything else, the MTP block included, with the head)
    const bool tied = f.find("output.weight") == nullptr;
    const bool ts_lm = ts_rank >= 0 && !tied && vcap.ts_lm && ts_lm_div(c0.n_vocab, n);
    const ExpCacheCfg ecfg = exp_cache_cfg();
    bool has_merged_exps = false;
    for (auto & t : f.tensors()) if (t.name.find(".ffn_gate_up_exps.weight") != std::string::npos) { has_merged_exps = true; break; }
    const bool use_ec = c0.qwen4 && !has_merged_exps && lo == 0 && hi == c0.n_layer && ts_rank < 0 && ecfg.enabled();
    size_t ec_exp_bytes = 0;
    for (auto & t : f.tensors()) {
        if (t.name == "token_embd.weight" && !tied) continue;
        if (t.name == "per_layer_token_embd.weight") continue;   // host mmap
        if (ts_rank > 0 && t.name == "token_embd.weight") continue;          // tied head: rank 0 only
        if (ts_rank > 0 && t.name == "output.weight" && !ts_lm) continue;    // unsharded lm head: rank 0 only
        const int il = t.name.rfind("blk.", 0) == 0 ? std::stoi(t.name.substr(4)) : -1;
        if ((!load_mtp || !mtp_path.empty()) && il >= c.n_layer) continue;   // --mtp-file replaces a built-in head
        if (il >= 0 && il < c.n_layer ? (il < lo || il >= hi) : !head) continue;
        if (ts_rank >= 0) {
            if (ts_lm && t.name == "output.weight") {
                TensorInfo h = t;
                h.ne[1] /= n;
                p.weights += mat_bytes(h);
                continue;
            }
            const TensorSlice s = ts_slice(c0, t, n);
            if (s.dim >= 0) {
                if (s.dim == 0) want_blocks(t, s.chunk, n);
                TensorInfo h = t;
                h.ne[s.dim] /= parts(t);
                p.weights += mat_bytes(h);
                continue;
            }
        }
        const size_t card_mb = rs ? rs_bytes(t) : qwen_mat_bytes(t);
        const bool is_routed_exp = use_ec && il >= 0 && il < c0.n_layer &&
            (t.name.find(".ffn_gate_exps.weight") != std::string::npos ||
             t.name.find(".ffn_up_exps.weight") != std::string::npos ||
             t.name.find(".ffn_down_exps.weight") != std::string::npos);
        if (is_routed_exp) ec_exp_bytes += card_mb;
        else p.weights += card_mb;
    }
    if (ec_exp_bytes > 0) {
        // Explicit pct/GB counts exact HBM2 expert slab; auto_fit reserves room for trunk/KV/scratch first.
        const double frac = (ecfg.pct >= 0.0 || ecfg.hbm_gb >= 0.0) ? exp_cache_fit_fraction(ec_exp_bytes, 0) : 0.0;
        p.weights += (size_t) ((double) ec_exp_bytes * frac) + (8ULL << 20);   // +8 MiB ptr/hit tables & bundle alignment
    }
    // KV: the attention layers of the trunk here, plus the MTP block when loaded (from this file or --mtp-file)
    int n_attn = 0, n_recr = 0;
    for (int il = lo; il < hi; ++il) (c.is_recr[il] ? n_recr : n_attn) += 1;
    if (load_mtp && head && mtp_path.empty()) for (int il = c.n_layer; il < c.n_layer_all; ++il) n_attn += !c.is_recr[il];
    if (load_mtp && head && !mtp_path.empty()) {
        GGUFFile m;
        m.open(mtp_path);
        const std::string pre = "blk." + std::to_string(c.n_layer) + ".";
        for (auto & t : m.tensors()) if (t.name.rfind(pre, 0) == 0) p.weights += rs ? rs_bytes(t) : qwen_mat_bytes(t);
        n_attn += 1;
    }
    const char * kve = getenv("G9_KV");
    const bool kv_rot = !kv_q8 && kve && !strcmp(kve, "rotor4");
    const size_t rb = kv_rot ? kv_rotor_row_bytes(KvQuantType::ROTOR4, c.head_dim)
                             : (kv_q8 ? 16 + c.head_dim : 2 * c.head_dim);
    p.per_token = (size_t) n_attn * 2 * c.n_head_kv * rb;
    // Drop unused legacy scores_ buffer unless G9_ATTN_OLD or a legacy shape (head_dim != 256 or G > 8) needs it.
    const char * aoe = getenv("G9_ATTN_OLD");
    const bool attn_old_env = aoe && *aoe && atoi(aoe) != 0;
    const bool use_scores = !(c.qwen4 && c.idx_pool > 0) && !kv_q8 && !kv_rot &&
                            (attn_old_env || c.head_dim != 256 || (c.n_head_kv > 0 && c.n_head / c.n_head_kv > 8));
    p.per_token_all = use_scores ? (size_t) c.n_head * 4 : 0;
    size_t host_slot = 0;
    if (c.qwen4 && c.idx_pool > 0) {   // QSA (qwen4_qsa.inc): pooled indexer keys, scores; raw keys (n_ctx rows, host KV: a ring)
        const char * kh = getenv("G9_KV_HOST");
        const bool host = kh && atoi(kh) != 0;
        const size_t DI = c.idx_dim, P = c.idx_pool, H = 2048;
        const size_t QG = getenv("G9_QSA_QG") ? std::max(5, atoi(getenv("G9_QSA_QG"))) : 64;
        size_t S = 12288;
        if (const char * se = getenv("G9_KV_SLOTS"); se && *se) {
            if (!strcmp(se, "auto")) S = 4096;   // tight-VRAM auto floor (qsa_slots() picks 4096 if < 2 GiB free)
            else S = (size_t) std::max(2048, atoi(se));
        }
        // G9_QSA_IP_HOST=1: 0 HBM2 per-token for ip_; else G9_QSA_IP_Q8=1: 136 B/block vs 256 B fp16
        const size_t ip_bytes = vcap.qsa_ip_host ? 0u : (vcap.qsa_ip_q8 ? 136u : DI * 2u);
        p.per_token += (size_t) n_attn * ip_bytes / P + QG * 4 / P + (host ? 8 / P : (size_t) n_attn * DI * 2);
        p.fixed += std::max((size_t) 65 * QG * c.n_head * (c.head_dim + 2) * 4, (size_t) (kv_q8 || kv_rot || host ? 0 : 512) * c.n_head * 2310 * 4);   // attention partials / the prompt kernels (qwen4_qsread.inc)
        if (host) {
            p.per_token -= (size_t) n_attn * 2 * c.n_head_kv * rb;   // K / V rows in host RAM
            host_slot = (size_t) n_attn * ((2 * H + P * S) * 2 * c.n_head_kv * rb + 2 * H * DI * 2);   // ring + cache, raw-key ring (a slot)
        }
    }
    const int n_recr_all = c.n_layer - c.n_attn_layers();
    const size_t state = (n_recr_all > 0 ? c.gdn_state_bytes() / n_recr_all * n_recr : 0) +
                         (size_t) n_recr * c.conv_dim() * (c.ssm_conv - 1) * 4;  // conv ping-pong
    p.ckpt_vram = state * std::max(0, ckpt_per_slot);
    p.per_slot = state + p.ckpt_vram + host_slot;
    // prefill chunk buffers, as sized in the Qwen35 constructor
    const size_t E = c.n_embd, F = c.n_ff, hd = c.head_dim;
    size_t row = 4 * (6 * E + c.conv_dim() + 2 * c.ssm_inner + 5 * c.n_head * hd + 2 * c.n_head_kv * hd + 3 * F +
                      2 * c.key_dim() + 2 * c.ssm_v_heads * c.ssm_state) + 2 * q8_bytes(std::max<int64_t>(F, 2 * E)) + 2 * (F + 2 * F) +
                 (size_t) c.n_expert_used * c.moe_row_bytes() + c.moe_token_bytes();   // MoE: K expert rows a token
    if (c.qwen4 && vcap.q4_scratch_alias) {
        row = (size_t) ((double) row * 0.45);   // G9_Q4_SCRATCH_ALIAS=1: phase-aliased prefill/MoE/PLE/HC arena
    }
    // the fp16 weight slots of the widest GEMM (dense: gate + up, or single F under G9_GEMM_NOFUSE_FFN; MoE: attention / GDN input projections),
    // and the MoE rows' padding (up to 7 an expert)
    const size_t FW = c.moe ? std::max<size_t>({F, (size_t) c.conv_dim(), (size_t) 2 * c.n_head * hd}) : F;
    const size_t gemm_slot_bytes = vcap.gemm_nofuse_ffn
        ? (c.moe ? FW * E * 2 : std::max<size_t>({F, (size_t) c.conv_dim(), (size_t) 2 * c.n_head * hd}) * E * 2)
        : (2 * FW * E * 2);
    // G9_FIT_QSA (default 1): keep the QSA buffers counted above; 0: overwritten as in 2.1.2 (they were never counted)
    static const bool qsa = !getenv("G9_FIT_QSA") || atoi(getenv("G9_FIT_QSA")) != 0;
    if (!qsa) p.fixed = 0;
    int eff_chunk = chunk_override > 0 ? chunk_override : CHUNK;
    if (vcap.explicit_mask & VRAM_CAP_SET_PCHUNK) {
        eff_chunk = vcap.prefill_chunk_override > 0 ? vcap.prefill_chunk_override : eff_chunk;
    } else if (vcap.prefill_chunk_override > 0) {
        eff_chunk = std::min(eff_chunk, vcap.prefill_chunk_override);
    } else if (vcap.vram_tight) {
        eff_chunk = std::min(eff_chunk, 256);
    }
    // Stop charging phantom 512 MiB (G9_ATTN_PF_MB) when FlashAttention-2 is active OR on Qwen4 QSA (uses qpart_, not Gemm::attn)
    const size_t attn_pf = ((c.qwen4 && c.idx_pool > 0) || fit_pf_fa2_on(c))
        ? 0u
        : (size_t) (getenv("G9_ATTN_PF_MB") ? std::max(0LL, atoll(getenv("G9_ATTN_PF_MB"))) : 512LL) * MB;
    const size_t gslots = (size_t) vram_cap_gemm_slot_factor(vcap);
    const size_t spare = vram_cap_spare_bytes(vcap);
    const size_t misc  = vram_cap_misc_bytes(vcap);
    p.fixed += (size_t) eff_chunk * row + gslots * gemm_slot_bytes + (size_t) 7 * c.n_expert * c.moe_row_bytes() + attn_pf + spare + misc;
    return p;
}

FitPlan fit_qwen_est(const GGUFFile & f, const QwenConfig & c, bool load_mtp, bool kv_q8, int ckpt_per_slot, const std::string & mtp_path,
                     int lo, int hi, bool head) {
    return fit_est(f, c, load_mtp, kv_q8, ckpt_per_slot, mtp_path, lo, hi, head, -1);
}

FitPlan fit_qwen_ts_est(const GGUFFile & f, const QwenConfig & c, bool load_mtp, bool kv_q8, int ckpt_per_slot, const std::string & mtp_path,
                        int rank, int n_cards) {
    return fit_est(f, c, load_mtp, kv_q8, ckpt_per_slot, mtp_path, 0, c.n_layer, true, std::max(0, rank), n_cards);
}

int ckpt_vram_per_slot(int n_slots) {
    const char * e = getenv("G9_CKPT_VRAM");
    if (e && *e) return std::max(0, atoi(e));
    return std::max(1, 4 / std::max(1, n_slots));
}

bool ckpt_split_host() {
    for (const char * v : {"G9_RSPLIT", "G9_TSPLIT", "G9_SPLIT"})
        if (const char * e = getenv(v); e && *e) return true;
    return false;
}

int fit_ckpt_vram(int n_slots) { return ckpt_split_host() ? 0 : ckpt_vram_per_slot(n_slots); }

size_t fit_left = SIZE_MAX;
size_t fit_extra = 0;

// ---- the cards of a run (one card, or those of a split) and what each holds

static const char * env_set(const char * name) { const char * e = getenv(name); return e && *e ? e : nullptr; }

int FitCards::tight(int n_slots) const {
    int r = 0;
    for (int i = 1; i < (int) c.size(); ++i) if (c[i].p.max_ctx(n_slots) < c[r].p.max_ctx(n_slots)) r = i;
    return r;
}

int FitCards::max_ctx(int n_slots) const { return c.empty() ? 0 : c[tight(n_slots)].p.max_ctx(n_slots); }

std::string FitCards::layers(const FitCard & x) const {
    std::string s;
    if (split_cuts.empty()) return s;
    for (int k : x.ranks)
        s += (s.empty() ? "[" : " + [") + std::to_string(k ? split_cuts[k - 1] : 0) + ", " +
             std::to_string(k < (int) split_cuts.size() ? split_cuts[k] : n_layer) + ")";
    return s;
}

// one plan that holds both (a card listed twice, for testing)
static FitPlan both(const FitPlan & x, const FitPlan & y) {
    FitPlan p = x;
    p.weights += y.weights; p.fixed += y.fixed; p.per_slot += y.per_slot;
    p.per_token += y.per_token; p.per_token_all += y.per_token_all; p.ckpt_vram += y.ckpt_vram;
    return p;
}

// rank (or stage) k on card dev: an entry of its own, or added to what that card already holds
static void add_rank(FitCards & r, int dev, int k, const std::string & role, const FitPlan & p) {
    r.devs.push_back(dev);
    for (FitCard & x : r.c)
        if (x.dev == dev) { x.p = both(x.p, p); x.role += " + " + role; x.ranks.push_back(k); return; }
    r.c.push_back({dev, role, p, {k}});
}

static constexpr int MAX_CARDS = 8;

// G9_ALLOW_DUP_DEVS=1 (testing): a card may be listed more than once, so that 3, 4 or 8 ranks run on two cards
static bool dup_devs_ok() { return fit_sw("G9_ALLOW_DUP_DEVS", false); }

// the numbers of "1,2,3" (spaces around them are fine); false when there is anything else
static bool int_list(const std::string & s, std::vector<int> & r) {
    for (const char * p = s.c_str();;) {
        while (*p == ' ') ++p;
        if (*p < '0' || *p > '9') return false;
        char * e = nullptr;
        const long v = strtol(p, &e, 10);
        if (v > 1 << 20) return false;
        r.push_back((int) v);
        for (p = e; *p == ' ';) ++p;
        if (!*p) return true;
        if (*p++ != ',') return false;
    }
}

// NAME=VAL, a card list a,b[,...]: min_cards to 8 of the n_dev visible cards (0: not checked), each once unless allow_dup
static std::vector<int> parse_cards(const char * name, const std::string & val, int n_dev, bool allow_dup, int min_cards = 2) {
    std::vector<int> r;
    const std::string what = std::string(name) + "=" + val + ": ";
    if (!int_list(val, r) || (int) r.size() < min_cards || (int) r.size() > MAX_CARDS)
        throw std::runtime_error(what + "want " + std::to_string(min_cards) + " to " + std::to_string(MAX_CARDS) + " card numbers with commas between them (a,b)");
    for (size_t i = 0; i < r.size(); ++i) {
        if (n_dev > 0 && r[i] >= n_dev) throw std::runtime_error(what + "no card " + std::to_string(r[i]) + " (" + std::to_string(n_dev) + " visible, numbered from 0)");
        if (!allow_dup && std::find(r.begin(), r.begin() + i, r[i]) != r.begin() + i)
            throw std::runtime_error(what + "card " + std::to_string(r[i]) + " twice: want different cards");
    }
    return r;
}

// G9_TSPLIT: also a,a without G9_ALLOW_DUP_DEVS (both halves on one card, for testing)
static std::vector<int> parse_tsplit(const std::string & val, int n_dev) {
    return parse_cards("G9_TSPLIT", val, n_dev, dup_devs_ok() || std::count(val.begin(), val.end(), ',') == 1);
}

static std::string rank_name(int k) { return "rank " + std::to_string(k); }

// Where to cut L layers into S stages: the S - 1 cuts with the most context on the tightest stage, and among those the smallest heaviest
// stage (two stages: the most even weights). plan(s, lo, hi): stage s with layers [lo, hi) and the room of its card. The first
// stage has at least k_lo layers, the others one. Dynamic programming over (stage, its end), twice: O(S L^2) plans of a few sums
static std::vector<int> pipeline_cuts(int S, int L, int k_lo, int n_slots, const std::function<FitPlan(int s, int lo, int hi)> & plan) {
    auto at = [&](int s, int h) { return (size_t) s * (L + 1) + h; };
    // fn(s, lo, hi) over every stage that leaves a layer for each of the others
    auto each = [&](const std::function<void(int, int, int)> & fn) {
        for (int s = 0; s < S; ++s)
            for (int h = s == S - 1 ? L : k_lo + s; h <= L - (S - 1 - s); ++h)
                for (int l = s ? k_lo + s - 1 : 0; l < (s ? h : 1); ++l) fn(s, l, h);
    };
    std::vector<int> ctx((size_t) S * (L + 1), -1);          // the most context of stages 0 .. s over layers [0, h)
    each([&](int s, int l, int h) {
        const int m = plan(s, l, h).max_ctx(n_slots);
        ctx[at(s, h)] = std::max(ctx[at(s, h)], s ? std::min(ctx[at(s - 1, l)], m) : m);
    });
    const int best = ctx[at(S - 1, L)];
    std::vector<size_t> big((size_t) S * (L + 1), SIZE_MAX);   // the least heaviest stage of 0 .. s, each with room for `best`
    std::vector<int> from((size_t) S * (L + 1), 0);
    each([&](int s, int l, int h) {
        const FitPlan p = plan(s, l, h);
        if (p.max_ctx(n_slots) < best) return;
        const size_t w = s ? std::max(big[at(s - 1, l)], p.weights) : p.weights;
        if (w < big[at(s, h)]) { big[at(s, h)] = w; from[at(s, h)] = l; }
    });
    std::vector<int> cuts(S - 1);
    for (int s = S - 1, h = L; s > 0; --s) cuts[s - 1] = h = from[at(s, h)];
    return cuts;
}

// the free memory of a card, read from it (dev -1: the current one)
void fit_room_gpu(int dev, FitPlan & p) {
    int prev = -1;
    if (dev >= 0) { G9_CK(hipGetDevice(&prev)); G9_CK(hipSetDevice(dev)); }
    p.free = device_free_bytes();
    p.total = device_total_bytes();
    if (dev >= 0) G9_CK(hipSetDevice(prev));
}

static FitCards fit_qwen_cards_with(const GGUFFile & f, const QwenConfig & c, bool load_mtp, bool kv_q8, int ckpt_per_slot,
                                    const std::string & mtp_path, int n_slots, int n_dev, const FitRoom & room,
                                    const VramCapCfg & vcap, int chunk_override) {
    const char * rs = env_set("G9_RSPLIT"), * ts = env_set("G9_TSPLIT"), * sp = env_set("G9_SPLIT");
    // what the Qwen35 constructor refuses, said before anything is loaded
    if (rs && ts) throw std::runtime_error("G9_RSPLIT and G9_TSPLIT exclude each other");
    if (sp && (rs || ts)) throw std::runtime_error(std::string(rs ? "G9_RSPLIT" : "G9_TSPLIT") + " and G9_SPLIT exclude each other");
    if (rs && !c.qwen4 && (c.moe || !getenv("G9_RSPLIT_DENSE"))) throw std::runtime_error("row split (G9_RSPLIT): Qwen4 only");
    if (ts && !mtp_path.empty()) throw std::runtime_error("tensor split: a separate drafter file is not supported yet");
    if (ts && n_slots > 4)
        throw std::runtime_error("tensor split (G9_TSPLIT): at most 4 slots (SLOTS / --slots); for more, use the layer split G9_SPLIT=1,0");
    if (ts && c.qwen4)
        throw std::runtime_error("tensor split (G9_TSPLIT) is not supported on Qwen4 in this version; for two cards, "
                                 "including two 16 GB cards, use the layer split: G9_SPLIT=1,0 (docs/multi-gpu.md)");
    FitCards r;
    if (ts) {
        const std::vector<int> devs = parse_tsplit(ts, n_dev);
        const int n = (int) devs.size();
        r.kind = "tensor split";
        FitPlan p = fit_est(f, c, load_mtp, kv_q8, 0, mtp_path, 0, c.n_layer, true, 0, n, &vcap, chunk_override);
        p.weights += fit_extra;
        add_rank(r, devs[0], 0, "rank 0, the head", p);
        p = fit_est(f, c, load_mtp, kv_q8, 0, mtp_path, 0, c.n_layer, true, 1, n, &vcap, chunk_override);
        for (int k = 1; k < n; ++k) add_rank(r, devs[k], k, rank_name(k), p);
    } else if (sp) {
        const std::string v = sp, what = "G9_SPLIT=" + v + ": ";
        const size_t colon = v.find(':');
        const std::vector<int> devs = parse_cards("G9_SPLIT", v.substr(0, colon), n_dev, dup_devs_ok());
        const int S = (int) devs.size(), L = c.n_layer;
        if (fit_extra > 0 && fit_sw("G9_SPLIT_DFLASH_CHECK", true))
            throw std::runtime_error("--dflash (the DFlash2 drafter) runs on one card or with the row split G9_RSPLIT, not with the layer split G9_SPLIT");
        r.kind = "layer split"; r.n_layer = L;
        const int k_lo = std::max(1, c.qwen4 ? c.ple_layer + 1 : 1), k_hi = L - 1;
        if (k_hi - k_lo + 1 < S - 1) throw std::runtime_error(what + "the model's " + std::to_string(L) + " layers are too few for " + std::to_string(S) + " cards");
        if (colon != std::string::npos && colon + 1 < v.size()) {
            std::vector<int> & k = r.split_cuts;
            if (!int_list(v.substr(colon + 1), k) || (int) k.size() != S - 1)
                throw std::runtime_error(what + std::to_string(S) + " cards need " + std::to_string(S - 1) + " layer number(s) after the colon: each card's first layer, from the second card on");
            for (int i = 0; i < S - 1; ++i)
                if (k[i] < (i ? k[i - 1] + 1 : k_lo) || k[i] > k_hi)
                    throw std::runtime_error(what + (S == 2 ? "K must be " : "the layer numbers must increase, within ") + std::to_string(k_lo) + " .. " + std::to_string(k_hi));
        }
        auto stage = [&](int lo, int hi, bool head) {
            return fit_est(f, c, load_mtp, kv_q8, 0, mtp_path, lo, hi, head, -1, 1, &vcap, chunk_override);
        };
        if (r.split_cuts.empty()) {
            const FitPlan base = stage(0, 0, false), home = stage(L, L, true);
            std::vector<FitPlan> sum(L + 1);
            for (int il = 0; il < L; ++il) {
                const FitPlan p = stage(il, il + 1, false);
                sum[il + 1].weights = sum[il].weights + p.weights - base.weights;
                sum[il + 1].per_token = sum[il].per_token + p.per_token - base.per_token;
                sum[il + 1].per_slot = sum[il].per_slot + p.per_slot - base.per_slot;
            }
            std::vector<size_t> free(S);
            for (int s = 0; s < S; ++s) {
                FitPlan p;
                room(devs[s], p);
                free[s] = p.free / std::count(devs.begin(), devs.end(), devs[s]);
            }
            r.split_cuts = pipeline_cuts(S, L, k_lo, n_slots, [&](int s, int lo, int hi) {
                FitPlan p = s == S - 1 ? home : base;
                p.weights += sum[hi].weights - sum[lo].weights;
                p.per_token += sum[hi].per_token - sum[lo].per_token;
                p.per_slot += sum[hi].per_slot - sum[lo].per_slot;
                p.free = free[s];
                return p;
            });
            r.k_chosen = true;
        }
        r.split_k = r.split_cuts[0];
        for (int s = 0; s < S; ++s) {
            const bool last = s == S - 1;
            const std::string role = S == 2 ? (last ? "home" : "far") : "stage " + std::to_string(s) + (last ? ", home" : "");
            add_rank(r, devs[s], s, role, stage(s ? r.split_cuts[s - 1] : 0, last ? L : r.split_cuts[s], last));
        }
    } else {
        if (!rs) {
            FitPlan p = fit_est(f, c, load_mtp, kv_q8, ckpt_per_slot, mtp_path, 0, c.n_layer, true, -1, 1, &vcap, chunk_override);
            p.weights += fit_extra;
            r.c = {{-1, "one card", p, {0}}};
        } else {
            const std::vector<int> devs = parse_cards("G9_RSPLIT", rs, n_dev, dup_devs_ok());
            r.kind = "row split";
            const FitPlan p = fit_est(f, c, load_mtp, kv_q8, 0, mtp_path, 0, c.n_layer, true, -2, (int) devs.size(), &vcap, chunk_override);
            for (int k = 0; k < (int) devs.size(); ++k) add_rank(r, devs[k], k, rank_name(k), p);
            r.c[0].p.weights += fit_extra;   // the DFlash2 drafter: the home card
        }
    }
    for (FitCard & x : r.c) room(x.dev, x.p);
    return r;
}

FitCards fit_qwen_cards(const GGUFFile & f, const QwenConfig & c, bool load_mtp, bool kv_q8, int ckpt_per_slot, const std::string & mtp_path,
                        int n_slots, int n_dev, const FitRoom & room) {
    const VramCapCfg vcap = vram_cap_cfg();
    FitCards r = fit_qwen_cards_with(f, c, load_mtp, kv_q8, ckpt_per_slot, mtp_path, n_slots, n_dev, room, vcap, 0);
    bool has_room = false, tight_headroom = false;
    for (const FitCard & x : r.c) {
        if (x.p.free > 0) {
            has_room = true;
            if (vram_cap_should_auto_tight(x.p.weights, x.p.free)) tight_headroom = true;
        }
    }
    if (has_room && !vcap.vram_tight && !vcap.vram_tight_explicit_off &&
        ((vcap.vram_tight_auto && tight_headroom) || r.max_ctx(n_slots) < 4096)) {
        VramCapCfg tcfg = vcap;
        vram_cap_apply_tight(tcfg);
        FitCards rt = fit_qwen_cards_with(f, c, load_mtp, kv_q8, ckpt_per_slot, mtp_path, n_slots, n_dev, room, tcfg, 0);
        if (rt.max_ctx(n_slots) > r.max_ctx(n_slots) || vcap.vram_tight_auto) {
            r = std::move(rt);
            r.auto_tight = true;
        }
    } else if (has_room && vcap.vram_tight_explicit_off && !(vcap.explicit_mask & VRAM_CAP_SET_PCHUNK) && r.max_ctx(n_slots) < 4096) {
        // Even with G9_VRAM_TIGHT=0, allow adaptive CHUNK shrink (1024 -> 512 -> 256) when G9_PCHUNK is unset.
        for (int ctry : {512, 256}) {
            FitCards rc = fit_qwen_cards_with(f, c, load_mtp, kv_q8, ckpt_per_slot, mtp_path, n_slots, n_dev, room, vcap, ctry);
            if (rc.max_ctx(n_slots) > r.max_ctx(n_slots)) r = std::move(rc);
            if (r.max_ctx(n_slots) >= 4096) break;
        }
    }
    return r;
}

int fit_qwen_ctx(const GGUFFile & f, const QwenConfig & c, bool load_mtp, bool kv_q8, int ckpt_per_slot, const std::string & mtp_path,
                 int n_ctx, bool ctx_given, int n_slots, const std::string & model_path) {
    int nd = 0;
    G9_CK(hipGetDeviceCount(&nd));
    const FitCards fc = fit_qwen_cards(f, c, load_mtp, kv_q8, ckpt_per_slot, mtp_path, n_slots, nd, fit_room_gpu);
    if (fc.auto_tight) {
        VramCapCfg tcfg = vram_cap_cfg();
        vram_cap_apply_tight(tcfg);
        vram_cap_export_tight_env(tcfg);
        const FitCard & tc = fc.c[fc.tight(n_slots)];
        fprintf(stderr, "fit: auto-tight VRAM mode active (weights %.2f GiB / %.2f GiB free, chunk=%d, 1slot=%d, transient=%d, ws=%d MiB -> max --ctx %d)\n",
                tc.p.weights / 1073741824.0, tc.p.free / 1073741824.0,
                tcfg.prefill_chunk_override > 0 ? tcfg.prefill_chunk_override : 256,
                tcfg.gemm_1slot ? 1 : 0, tcfg.gemm_transient ? 1 : 0, tcfg.rocblas_ws_mb, fc.max_ctx(n_slots));
    }
    if (!fc.split_k) {
        if (fc.c.size() > 1)   // row or tensor split: the card with the least room decides
            for (const FitCard & x : fc.c)
                fprintf(stderr, "fit: %s: card %d (%s): weights %.1f GB, KV %.0f KiB a token, %.1f GB free (most that fits: --ctx %d)\n", fc.kind, x.dev,
                        x.role.c_str(), gb(x.p.weights), (x.p.per_token + x.p.per_token_all) / 1024.0, gb(x.p.free), x.p.max_ctx(n_slots));
        return fit_ctx(fc.c[fc.tight(n_slots)].p, n_ctx, ctx_given, n_slots, model_path);
    }
    const int mx = fc.max_ctx(n_slots), S = fc.n_ranks();
    if (fc.k_chosen) {
        std::string v, k;
        for (int d : fc.devs) v += (v.empty() ? "" : ",") + std::to_string(d);
        for (int x : fc.split_cuts) k += (k.empty() ? "" : ",") + std::to_string(x);
        setenv("G9_SPLIT", (v + ":" + k).c_str(), 1);   // the Qwen35 constructor reads it
        fprintf(stderr, "fit: layer split: %s = %s chosen (G9_SPLIT=%s:%s)\n", S == 2 ? "K" : "cuts", k.c_str(), v.c_str(), k.c_str());
    }
    auto lines = [&](int ctx) {
        for (const FitCard & x : fc.c)
            fprintf(stderr, "fit: card %d (%s, layers %s): weights %.1f GB + buffers %.1f GB + KV %.0f KiB a token x %d tokens: %.1f of %.1f GB free\n", x.dev,
                    x.role.c_str(), fc.layers(x).c_str(), gb(x.p.weights), gb(x.p.fixed + (size_t) n_slots * x.p.per_slot),
                    (x.p.per_token + x.p.per_token_all) / 1024.0, ctx, gb(x.p.need(ctx, n_slots)), gb(x.p.free));
    };
    const std::string cards = fc.c.size() == 2 ? "the two cards" : fc.c.size() == 1 ? "the card" : "the " + std::to_string(fc.c.size()) + " cards";
    if (mx <= 0) {
        lines(0);
        throw std::runtime_error(model_path + " does not fit on " + cards + ", not even with a tiny context: a smaller quant is needed.");
    }
    // G9_SPLIT_MIN_CTX (audit2-split finding 1, default 1): one card's floor; 2.1.2 started a split with 1024 tokens
    if (mx < 4096 && fit_sw("G9_SPLIT_MIN_CTX", true)) {
        lines(mx);
        throw std::runtime_error(model_path + " does not fit on " + cards + " with a usable context: the most that fits is --ctx " +
                                 std::to_string(mx) + (n_slots > 1 ? " per slot" : "") + ", under the 4096 a chat needs.\n"
                                 "  Try a smaller quant, --kv q8_0 (half the KV cache), fewer --slots, --mtp 0, or close other programs using the GPUs.");
    }
    const int ctx = std::min(n_ctx, mx);
    if (n_ctx > mx && ctx_given) {
        lines(mx);
        throw std::runtime_error("--ctx " + std::to_string(n_ctx) + " does not fit on " + cards + "; the most that fits is --ctx " + std::to_string(mx) +
                                 (n_slots > 1 ? " per slot" : "") + ".\n  --kv q8_0 halves the KV cache, and fewer --slots need less.");
    }
    lines(ctx);
    fprintf(stderr, "fit: layer split: most that fits --ctx %d%s\n", mx, n_slots > 1 ? " per slot" : "");
    if (n_ctx > mx) fprintf(stderr, "fit: --ctx %d does not fit on %s; using --ctx %d (the most that fits)\n", n_ctx, cards.c_str(), mx);
    return ctx;
}

FitPlan fit_flint(const GGUFFile & f, const FlintConfig & c, int n_ubatch, int ckpt, int swa_keep) {
    setenv("G9_LAYOUT", "v4", 0);   // before the first pick_layout (it reads G9_LAYOUT once)
    FitPlan p;
    for (auto & t : f.tensors()) {
        if (t.name == "token_embd.weight") continue;   // embedded on the host
        if (flint_is_mat(t)) { p.weights += mat_bytes(t); continue; }
        const size_t n = (size_t) t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
        p.weights += ((n * 4 + 255) & ~(size_t) 255) + 256;
        if (t.name.find("ffn_gate_inp") != std::string::npos) p.weights += ((n * 2 + 255) & ~(size_t) 255) + 256;   // the BF16 decode router
    }
    // full-attention layers keep n_ctx rows, the sliding-window ones a ring of n_swa + n_ubatch rows (f16 K and V)
    const int T = std::max(1, n_ubatch), HK = c.n_head_kv, D = c.head_dim, E = c.n_embd, H = c.n_head;
    const int nf = c.n_full(), ns = c.n_layer - nf;
    const size_t row = (size_t) 2 * HK * D * 2;
    p.per_token = (size_t) nf * row;
    const size_t ring = (size_t) ns * (c.n_swa + T + std::max(0, swa_keep)) * row;
    p.per_slot = ring + (size_t) std::max(0, ckpt) * ring;
    // chunk buffers as the constructor sizes them (the largest), then the engine spare
    const size_t F = c.expert_ff, KU = c.n_expert_used, rows = (size_t) T * KU + 7 * c.n_expert, FF = std::max(c.n_ff, c.shexp_ff);
    p.fixed = (size_t) c.n_vocab * 4 + rows * (2 * F + E) * 4 * 2 + (size_t) T * H * D * 4 * 3 + (size_t) T * E * 4 * 12 +
              (size_t) T * FF * 4 * 3 + SPARE + MISC;
    p.free = device_free_bytes();
    p.total = device_total_bytes();
    p.ink = true;   // the Inkling hints: no MTP, no q8_0 KV, one sequence
    return p;
}

FitPlan fit_ink(const GGUFFile & f, const InklingConfig & c, int n_ubatch, int ckpt, bool kv_q8) {
    FitPlan p;
    // weights as Inkling's constructor loads them: the dense attention / expert matrices and output repacked, the
    // rest fp32 arrays, the embedding on the host
    for (auto & t : f.tensors()) {
        if (t.name == "token_embd.weight") {   // on the device too for the greedy chain (q8_0; G9_INK_CHAIN=0: host only)
            const char * ch = getenv("G9_INK_CHAIN");
            if (t.type == GGML_TYPE_Q8_0 && (!ch || atoi(ch) != 0)) p.weights += ggml_row_size(t.type, t.ne[0]) * t.ne[1];
            continue;
        }
        const std::string & n = t.name;
        bool mat = n == "output.weight" || n.find("_exps.weight") != std::string::npos;
        for (const char * s : {".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight", ".attn_gate.weight"})
            mat = mat || n.find(s) != std::string::npos;
        if (mat) p.weights += mat_bytes(t);
        else p.weights += (((size_t) t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3] * 4 + 255) & ~(size_t) 255) + 256;
    }
    // the visits (blocks before the loop once, the loop loop_count times, the rest once): full ones keep n_ctx rows,
    // SWA ones a ring of n_swa + n_ubatch rows
    const int T = std::max(1, n_ubatch), HK = c.n_head_kv[0], D = c.head_dim, E = c.n_embd;
    int n_full = 0, n_swa = 0;
    for (int b = 0; b < c.n_block; ++b) {
        const int k = (b >= c.loop_start && b < c.loop_end) ? c.loop_count : 1;
        (c.is_swa[b] ? n_swa : n_full) += k;
    }
    const char * ke = getenv("G9_INK_KV");
    kv_q8 = kv_q8 || (ke && !strcmp(ke, "q8_0"));   // as Inkling's constructor (ink_kv_q8_env)
    const size_t row = kv_q8 ? (size_t) 2 * HK * (D + D / 32 * 2) : (size_t) 2 * HK * D * 2;   // K and V: f16, or q8_0 (int8 + f16 scale a 32)
    p.per_token = (size_t) n_full * row;
    const size_t ring = (size_t) n_swa * (c.n_swa + T) * row, conv = (size_t) (n_full + n_swa) * 3 * (2 * HK * D + 2 * E) * 4;
    p.ckpt_vram = (size_t) std::max(0, ckpt) * (ring + conv);
    p.per_slot = ring + conv + p.ckpt_vram;
    // chunk buffers, as sized in the constructor (the largest ones; the rest is in MISC)
    const size_t F = c.expert_ff, KU = c.n_expert_used, rows = (size_t) T * KU + 7 * c.n_expert;
    const size_t mx = std::max({(size_t) c.n_head[0] * D, (size_t) 2 * E, 2 * F});
    p.fixed = (size_t) c.n_vocab * 4 + (size_t) (2 * c.n_eval + 8) * T * E * 4 + rows * (2 * F + E) * 4 +
              (size_t) 8 * T * mx * 4 + (size_t) 11 * T * E * 4 + (size_t) T * std::max(c.rel_extent, c.n_swa) * c.n_head[0] * 4 + SPARE + MISC;
    p.free = device_free_bytes();
    p.total = device_total_bytes();
    p.ink = true;
    return p;
}

// DFlash-2 beside a target split over n cards: about half of it on each of two (gl_dflash_target, G9_DFL_TS), else whole on the home card.
// Which drafter fit_extra counts, it does not say, but its size does: under a TQ1_0 repack's figure it has none (g9-info asks for the taps
// alone, perhaps beside a vision tower), under the published file's it is that repack. false: nothing is split
static bool glimmer_drafter_split(int n_taps, int n, bool lm_split, int64_t n_vocab, DFlash2Drafter::Split & s) {
    if (n != 2 || !lm_split || n_taps < 1 || !DFlash2Drafter::split_on()) return false;
    s = DFlash2Drafter::split_bytes(n_vocab, true);
    if (fit_extra < s.whole) s = DFlash2Drafter::split_bytes(n_vocab, false);
    return fit_extra >= s.whole;
}

KvQuantType fit_glimmer_kv(const std::string & arg) {
    const char * eg = env_set("G9_GL_KV"), * ek = env_set("G9_KV");
    const std::string v = !arg.empty() ? arg : eg ? eg : ek ? ek : "f16";
    if (v == "f16") return KvQuantType::F16;
    if (v == "q8_0") return KvQuantType::Q8_0;
    if (v == "f16-q8_0") return KvQuantType::F16_Q8;
    if (v == "rotor4") return KvQuantType::ROTOR4;
    throw std::runtime_error((!arg.empty() ? "--kv " : eg ? "G9_GL_KV=" : "G9_KV=") + v + ": Muse Glimmer's KV cache is f16, q8_0, f16-q8_0 or rotor4");
}

const char * fit_glimmer_kv_name(KvQuantType t) {
    return t == KvQuantType::Q8_0 ? "q8_0" : t == KvQuantType::F16_Q8 ? "f16-q8_0" : t == KvQuantType::ROTOR4 ? "rotor4" : "f16";
}

static FitPlan fit_glimmer_est_with(const GGUFFile & f, const GlimmerConfig & c0, int chunk, int n_taps, int rank, int n_cards, int kv_type,
                                    const VramCapCfg & vcap) {
    FitPlan p;   // its hints: fit_glimmer_ctx (not Inkling's, p.ink)
    const bool tied = f.find("output.weight") == nullptr;
    const int n = rank >= 0 ? n_cards : 1;
    GlimmerConfig c = c0;
    bool uneven_ff = false;
    if (rank >= 0) {   // as glimmer_ts_config (with uneven 256-block FFN split for n > 2 when n_ff % (256 * n) != 0, e.g. 19968 over 4 -> 19/19/20/20)
        want_ranks("tensor split", rank, n);
        if (c.n_head % n || !cut_kv_heads(c.n_head_kv, n))
            throw std::runtime_error("tensor split: head count (" + std::to_string(c0.n_head) + " q / " + std::to_string(c0.n_head_kv) + " kv) does not divide" + over(n));
        c.n_head /= n;
        if (n < 3) {
            if (c.n_ff % (256 * n)) throw std::runtime_error("tensor split: a card's feed-forward width" + over(n) + " is not a multiple of 256");
            c.n_ff /= n;
        } else {
            if (c.n_ff % 256 || c.n_ff / 256 < n)
                throw std::runtime_error("tensor split: a card's feed-forward width" + over(n) + " is not a multiple of 256");
            const int b = c.n_ff / 256, q = b / n, big_r = n - b % n;
            uneven_ff = (b % n) != 0;
            c.n_ff = (q + (rank >= big_r ? 1 : 0)) * 256;
        }
    }
    const bool lm_split = rank >= 0 && !tied && glimmer_ts_lm_on() && c.n_vocab % n == 0;   // else the lm head is rank 0's
    size_t big = 0;   // the largest prefill GEMM group (int8 weights + scales)
    const int host_layers = vcap.gl_host_layers > 0 ? std::min(vcap.gl_host_layers, c0.n_layer) : 0;
    const int host_first = c0.n_layer - host_layers;
    for (auto & t0 : f.tensors()) {
        const bool lm = t0.name == "output.weight";
        if (t0.name == "token_embd.weight" && (!tied || rank > 0)) continue;   // looked up on the host; tied: also the lm head
        if (lm && rank > 0 && !lm_split) continue;
        if (host_layers > 0 && t0.name.rfind("blk.", 0) == 0) {
            const int il = std::stoi(t0.name.substr(4));
            if (il >= host_first && (t0.name.find(".ffn_gate.weight") != std::string::npos ||
                                     t0.name.find(".ffn_up.weight") != std::string::npos ||
                                     t0.name.find(".ffn_down.weight") != std::string::npos)) continue;   // G9_GL_HOST_LAYERS
        }
        TensorInfo t = t0;
        if (rank >= 0) {
            const bool is_ffn = t.name.find(".ffn_gate.weight") != std::string::npos ||
                                t.name.find(".ffn_up.weight") != std::string::npos ||
                                t.name.find(".ffn_down.weight") != std::string::npos;
            if (uneven_ff && is_ffn) {
                const int d = t.name.find(".ffn_down.weight") != std::string::npos ? 0 : 1;
                t.ne[d] = c.n_ff;
            } else {
                const TensorSlice s = lm ? TensorSlice{lm_split ? 1 : -1, c0.n_vocab} : glimmer_ts_slice(c0, t0);
                if (s.dim == 0) want_blocks(t0, s.chunk, n);
                const bool kv = t.name.find(".attn_k.weight") != std::string::npos || t.name.find(".attn_v.weight") != std::string::npos;
                if (s.dim >= 0) t.ne[s.dim] /= kv ? c0.n_head_kv / c.n_head_kv : n;
            }
        }
        p.weights += mat_bytes(t);
    }
    const size_t E = c.n_embd, F = c.n_ff, HQ = (size_t) c.n_head * c.head_dim, HK = (size_t) c.n_head_kv * c.head_dim;
    // G9_GL_GEMM_NOFUSE / vram_tight: unfused gate & up halves peak GEMM weight scratch (F * E instead of 2 * F * E)
    big = vcap.gemm_nofuse_ffn
        ? std::max({F * E, (2 * HQ + 2 * HK) * E})
        : std::max({2 * F * E, (2 * HQ + 2 * HK) * E, F * E});
    int eff_chunk = chunk;
    if (vcap.explicit_mask & VRAM_CAP_SET_PCHUNK) {
        eff_chunk = vcap.prefill_chunk_override > 0 ? vcap.prefill_chunk_override : chunk;
    } else if (vcap.prefill_chunk_override > 0) {
        eff_chunk = std::min(chunk, vcap.prefill_chunk_override);
    } else if (vcap.vram_tight) {
        eff_chunk = std::min(chunk, 256);
    }
    const size_t T = (size_t) std::max(eff_chunk, 24), NMAX = 24;
    const size_t swa_row = vcap.gl_swa_q8 ? ((size_t) c.n_head_kv * 2 * 136u) : (HK * 2 * 2);   // K + V of an SWA position (G9_GL_SWA_KV=q8_0 vs f16)
    const KvQuantType gl_kv = kv_type >= 0 ? static_cast<KvQuantType>(kv_type) : fit_glimmer_kv("");
    p.per_token = (size_t) c.n_global() * (size_t) c.n_head_kv *
                  (kv_rotor_k_row_bytes(gl_kv, c.head_dim) + kv_rotor_v_row_bytes(gl_kv, c.head_dim));
    // SWA layers: a window of n_swa - 1 rows plus a pass (chunk) and the shift scratch (glimmer.hip swa_slide)
    p.per_slot = (size_t) c.n_swa_layers() * (c.n_swa + T) * swa_row + (size_t) c.n_swa * swa_row;
    if (gl_kv != KvQuantType::F16) {
        KvRotorCache kc;
        kc.type = gl_kv; kc.D = c.head_dim; kc.n_kvh = c.n_head_kv;
        kc.p.n_sink = 8; kc.p.n_ring = 96;   // LB_SINK, LB_RING (lbw_ + lbs_)
        p.per_slot += (size_t) c.n_global() * 4 * kv_rotor_window_bytes(kc);
    }
    // pass buffers (T rows): residual x2, xn, t, q8, q / gate / ao, k / v, ffn gate / up; logits (NMAX rows, rank 0); taps;
    // attention partials; prefill attention budget (0 when FlashAttention-2 is active, else G9_GL_ATTN_MB); GEMM slots (1 or 2); CommN mailboxes (>2 cards)
    const size_t lg_bytes = lm_split ? NMAX * (size_t) (c.n_vocab / n) * 4 : (rank > 0 ? 0 : NMAX * (size_t) c.n_vocab * 4);
    const size_t q8 = (size_t) (std::max(E, F) / 32) * 36;
    const size_t gslots = (size_t) vram_cap_gemm_slot_factor(vcap);
    const size_t attn_pf = fit_gl_fa2_on()
        ? 0u
        : ((size_t) (getenv("G9_GL_ATTN_MB") ? std::max(0, atoi(getenv("G9_GL_ATTN_MB"))) : 256) << 20);
    const size_t spare = vram_cap_spare_bytes(vcap);
    const size_t misc  = vram_cap_misc_bytes(vcap);
    p.fixed = T * (4 * E * 4 + q8 + 3 * HQ * 4 + 2 * HK * 4 + 2 * F * 4) + lg_bytes +
              T * (size_t) n_taps * E * 4 + (size_t) 1024 * 16 * 130 * 4 + attn_pf + gslots * (big * 3 / 2) +
              (n > 2 ? ((size_t) 64 << 20) : 0) + spare + misc;
    if (rank <= 0) p.weights += fit_extra;   // beside it on the home card: g9-server's DFlash2 drafter (weights, ring, scratch), the vision tower
    if (DFlash2Drafter::Split s; glimmer_drafter_split(n_taps, n, lm_split, c.n_vocab, s)) {
        // card 0 without the halves card 1 has (DFlash2Drafter::split_bytes); half of a context's ring, one a slot, on each
        const size_t ring = DFlash2Ctx::bytes() / 2;
        if (rank == 0) { p.weights -= std::min(fit_extra, s.off0); p.per_slot -= std::min(p.per_slot, ring); }
        else           { p.weights += s.card1; p.per_slot += ring; }
    }
    return p;
}

FitPlan fit_glimmer_est(const GGUFFile & f, const GlimmerConfig & c0, int chunk, int n_taps, int rank, int n_cards, int kv_type) {
    return fit_glimmer_est_with(f, c0, chunk, n_taps, rank, n_cards, kv_type, vram_cap_cfg());
}

static FitCards fit_glimmer_cards_with(const GGUFFile & f, const GlimmerConfig & c, int chunk, int n_taps, int n_dev,
                                       const FitRoom & room, int kv_type, const VramCapCfg & vcap) {
    FitCards r;
    if (const char * ts = env_set("G9_TSPLIT")) {
        const std::vector<int> devs = parse_tsplit(ts, n_dev);
        const int n = (int) devs.size();
        r.kind = "tensor split";
        add_rank(r, devs[0], 0, "rank 0", fit_glimmer_est_with(f, c, chunk, n_taps, 0, n, kv_type, vcap));
        const FitPlan p = fit_glimmer_est_with(f, c, chunk, n_taps, 1, n, kv_type, vcap);   // the ranks past 0 hold the same
        for (int k = 1; k < n; ++k) add_rank(r, devs[k], k, rank_name(k), p);
    } else {
        r.c = {{-1, "one card", fit_glimmer_est_with(f, c, chunk, n_taps, -1, 2, kv_type, vcap), {0}}};
    }
    for (FitCard & x : r.c) room(x.dev, x.p);
    return r;
}

FitCards fit_glimmer_cards(const GGUFFile & f, const GlimmerConfig & c, int chunk, int n_taps, int n_dev, const FitRoom & room, int kv_type) {
    const VramCapCfg vcap = vram_cap_cfg();
    FitCards r = fit_glimmer_cards_with(f, c, chunk, n_taps, n_dev, room, kv_type, vcap);
    bool has_room = false, tight_headroom = false;
    for (const FitCard & x : r.c) {
        if (x.p.free > 0) {
            has_room = true;
            if (vram_cap_should_auto_tight(x.p.weights, x.p.free)) tight_headroom = true;
        }
    }
    if (has_room && !vcap.vram_tight && !vcap.vram_tight_explicit_off &&
        ((vcap.vram_tight_auto && tight_headroom) || r.max_ctx(1) < 4096)) {
        VramCapCfg tcfg = vcap;
        vram_cap_apply_tight(tcfg);
        FitCards rt = fit_glimmer_cards_with(f, c, chunk, n_taps, n_dev, room, kv_type, tcfg);
        if (rt.max_ctx(1) > r.max_ctx(1) || vcap.vram_tight_auto) {
            r = std::move(rt);
            r.auto_tight = true;
        }
    } else if (has_room && vcap.vram_tight_explicit_off && !(vcap.explicit_mask & VRAM_CAP_SET_PCHUNK) && r.max_ctx(1) < 4096) {
        for (int ctry : {512, 256}) {
            if (ctry >= chunk) continue;
            FitCards rc = fit_glimmer_cards_with(f, c, ctry, n_taps, n_dev, room, kv_type, vcap);
            if (rc.max_ctx(1) > r.max_ctx(1)) r = std::move(rc);
            if (r.max_ctx(1) >= 4096) break;
        }
    }
    return r;
}

// what to try when a model or a --ctx does not fit
struct FitHints { std::string model, ctx; };
static int fit_ctx_hints(const FitPlan & p, int n_ctx, bool ctx_given, int n_slots, const std::string & model_path, const FitHints & hints);

int fit_glimmer_ctx(const GGUFFile & f, const GlimmerConfig & c, int chunk, int n_taps, int n_ctx, bool ctx_given, int n_slots, const std::string & model_path, int kv_type) {
    int nd = 0;
    G9_CK(hipGetDeviceCount(&nd));
    FitCards fc = fit_glimmer_cards(f, c, chunk, n_taps, nd, fit_room_gpu, kv_type);
    if (fc.auto_tight) {
        VramCapCfg tcfg = vram_cap_cfg();
        vram_cap_apply_tight(tcfg);
        vram_cap_export_tight_env(tcfg);
        const FitCard & tc = fc.c[fc.tight(n_slots)];
        fprintf(stderr, "fit: auto-tight VRAM mode active (glimmer weights %.2f GiB / %.2f GiB free, chunk=%d, 1slot=%d, nofuse=%d, swa_q8=%d, ws=%d MiB -> max --ctx %d)\n",
                tc.p.weights / 1073741824.0, tc.p.free / 1073741824.0,
                tcfg.prefill_chunk_override > 0 ? tcfg.prefill_chunk_override : 256,
                tcfg.gemm_1slot ? 1 : 0, tcfg.gemm_nofuse_ffn ? 1 : 0, tcfg.gl_swa_q8 ? 1 : 0,
                tcfg.rocblas_ws_mb, fc.max_ctx(n_slots));
    }
    // Multi-slot auto-tight check when 1-slot fit >= 4096 but n_slots > 1 pushed max_ctx < 4096
    if (n_slots > 1 && !fc.auto_tight && fc.max_ctx(n_slots) < 4096) {
        const VramCapCfg vcap = vram_cap_cfg();
        if (!vcap.vram_tight && !vcap.vram_tight_explicit_off) {
            VramCapCfg tcfg = vcap;
            vram_cap_apply_tight(tcfg);
            FitCards rt = fit_glimmer_cards_with(f, c, chunk, n_taps, nd, fit_room_gpu, kv_type, tcfg);
            if (rt.max_ctx(n_slots) > fc.max_ctx(n_slots)) {
                fc = std::move(rt);
                fc.auto_tight = true;
                vram_cap_export_tight_env(tcfg);
                fprintf(stderr, "fit: auto-tight VRAM mode active (glimmer %d slots -> max --ctx %d per slot)\n",
                        n_slots, fc.max_ctx(n_slots));
            }
        }
    }
    if (fc.c.size() > 1) {
        std::string s;
        for (const FitCard & x : fc.c)
            s += (s.empty() ? "card " : ", card ") + std::to_string(x.dev) + (s.empty() ? " most that fits" : "") + " --ctx " + std::to_string(x.p.max_ctx(n_slots));
        fprintf(stderr, "fit: tensor split: %s%s\n", s.c_str(), n_slots > 1 ? ", per slot" : "");
    }
    if (n_slots > 1) {
        const FitPlan & p = fc.c[fc.tight(n_slots)].p;
        fprintf(stderr, "fit: %d slots: each %.0f MB of sliding-window rings and %.1f KiB a token of its context, a card\n", n_slots, p.per_slot / 1e6, p.per_token / 1024.0);
    }
    // f16 KV, no MTP head: what is left to give is the second card, what is loaded beside the model, the chunk
    std::string what;
    if (fc.c.size() == 1) what += "G9_TSPLIT=0,1 to split it over two cards, ";
    if (n_slots > 1) what += "fewer --slots, ";
    if (fit_extra && fc.tight(n_slots) == 0) what += "running without --dflash-file, or --mmproj with G9_VISION_GPU=0 (" + std::to_string(fit_extra / MB) + " MB are kept for them), ";
    if (chunk > 256) what += "G9_PCHUNK=256 (smaller prefill buffers), ";
    FitHints h;
    h.model = "  Try " + what + "a smaller quant of Muse Glimmer, or close other programs using the GPU.";
    h.ctx = "\n  To make room: " + what + "or close other programs using the GPU.";
    return fit_ctx_hints(fc.c[fc.tight(n_slots)].p, std::min(n_ctx, c.n_ctx_train), ctx_given, n_slots, model_path, h);
}

// ---- NemoChonk: the sizes below follow the NemoChonk constructor (nemochonk.hip) line by line

static constexpr size_t NEMO_MARGIN = 640 * MB;   // env_bytes_pct: what the expert pool leaves free (prefill GEMM, runtime)
static constexpr size_t NEMO_MTP_COLS = 16;       // nemochonk.hip MTP_COLS: rows of the MTP block's KV cache a launch

KvQuantType fit_nemo_kv(const std::string & arg) {
    const char * e = env_set("G9_KV");
    const std::string v = !arg.empty() ? arg : e ? e : "f16";
    if (v == "f16") return KvQuantType::F16;
    if (v == "q8_0") return KvQuantType::Q8_0;
    if (v == "rotor4") return KvQuantType::ROTOR4;
    throw std::runtime_error((arg.empty() ? "G9_KV=" : "--kv ") + v + ": NemoChonk's KV cache is f16, q8_0 or rotor4");
}

const char * fit_nemo_kv_name(KvQuantType t) { return t == KvQuantType::Q8_0 ? "q8_0" : t == KvQuantType::ROTOR4 ? "rotor4" : "f16"; }

// the widest verify_n, as the constructor takes NemoOptions::spec_max
static int nemo_vmax(const FitNemoOpts & o) { return o.spec_max < 0 ? (o.mtp_path.empty() ? 0 : NEMO_SPEC_COLS) : std::min(o.spec_max, NEMO_SPEC_COLS); }

// the MoE layers whose experts share the HBM2 pool: the MTP block is one more, unless G9_NEMO_MTP_GTT (or vram_tight) keeps its experts in host memory
static int nemo_pool_layers(const NemoChonkConfig & c, const FitNemoOpts & o, const VramCapCfg & vcap) {
    const char * g = env_set("G9_NEMO_MTP_GTT");
    const bool mtp_gtt = g ? (atoi(g) != 0) : vcap.vram_tight;
    return c.n_moe_layers() + (!o.mtp_path.empty() && !mtp_gtt ? 1 : 0);
}

static int nemo_expert_ff(const NemoChonkConfig & c) {
    for (int i = 0; i < c.n_layer; ++i) if (c.ffn_exp[i] > 0) return c.ffn_exp[i];
    return 4096;
}

// a card's part of one expert: its up and down matrices in the MX4 layout (mx4_mat_bytes: 64 rows x 128 weights in 17 * 256 bytes)
static size_t nemo_expert_bytes(const NemoChonkConfig & c, int n_cards) {
    auto mx4 = [](int K, int N) { return (size_t) (N / 64) * (size_t) (K / 128) * 17 * 256; };
    const int ff = nemo_expert_ff(c) / n_cards;
    return mx4(c.moe_latent, ff) + mx4(ff, c.moe_latent);
}

static bool nemo_staged() {
    const char * e = env_set("G9_NEMO_HOST_STAGE");
    return e && atoi(e) != 0;
}

static bool nemo_pool_set() { return env_set("G9_EXP_CACHE_PCT") || env_set("G9_EXP_CACHE_GB"); }

// experts a layer in HBM2 when `left` bytes are free after everything else is allocated (env_bytes_pct)
static int nemo_experts_hbm(const NemoChonkConfig & c, int n_cards, size_t left, int n_pool, size_t margin = NEMO_MARGIN) {
    const size_t layer = (size_t) n_pool * nemo_expert_bytes(c, n_cards);   // one expert of every layer in the pool
    if (!layer) return 0;
    size_t budget = left > margin ? left - margin : 0;
    if (const char * e = env_set("G9_EXP_CACHE_PCT"))
        budget = (size_t) ((double) (layer * c.n_expert) * (std::max(0.0, std::min(100.0, atof(e))) / 100.0));
    else if (const char * g = env_set("G9_EXP_CACHE_GB"))
        budget = (size_t) (std::max(0.0, atof(g)) * (double) (1ULL << 30));
    return (int) std::min<size_t>(c.n_expert, budget / layer);
}

// the dimension the split over cards cuts (the constructor's `slice`), -1: the tensor is whole on every card
static int nemo_cut(const NemoChonkConfig & c, const TensorInfo & t, bool shard_lat = false) {
    auto has = [&](const char * n) { return t.name.find(n) != std::string::npos; };
    if (t.name == "output.weight") return 1;
    const int b = blk_index(t.name);
    if (b < 0 || b >= c.n_layer) return -1;
    if (c.is_recr(b)) {
        for (const char * n : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight", "ssm_alpha.weight", "ssm_beta.weight"})
            if (has(n)) return 1;
    } else if (has("attn_q.weight")) return 1;
    if (has("attn_output.weight")) return 0;
    if (c.ffn_dense[b] > 0) {
        if (has("ffn_up.weight")) return 1;
        if (has("ffn_down.weight")) return 0;
    }
    if (c.ffn_exp[b] > 0) {
        if (has("ffn_up_shexp.weight")) return 1;
        if (has("ffn_down_shexp.weight")) return 0;
        if (shard_lat && (has("ffn_latent_down.weight") || has("ffn_latent_up.weight"))) return 1;
    }
    return -1;
}

int fit_nemo_ubatch() {
    const char * e = getenv("G9_NEMO_UB");
    return e ? std::max(1, atoi(e)) : NemoOptions().n_ubatch;
}

FitPlan fit_nemo_est(const GGUFFile & f, const NemoChonkConfig & c, int n_ubatch, int rank, int n_cards, const FitNemoOpts & o) {
    FitPlan p;
    const VramCapCfg vcap = vram_cap_cfg();
    const char * rbe = env_set("G9_NEMO_ROUTER_BF16");
    const bool router_bf16 = rbe ? (atoi(rbe) != 0) : vcap.vram_tight;
    const bool mtp = !o.mtp_path.empty();
    const size_t vmax = (size_t) nemo_vmax(o);
    const int ff_full = nemo_expert_ff(c);
    if (n_cards != 1 && n_cards != 2 && n_cards != 4 && n_cards != 8)
        throw std::runtime_error("nemochonk: runs on 1, 2, 4 or 8 cards, not " + std::to_string(n_cards));
    if (ff_full % (n_cards * 128) != 0) throw std::runtime_error("nemochonk: expert ff not divisible by 128 * n_cards");
    auto divides = [&](int v, const char * what) {
        if (v % n_cards) throw std::runtime_error(std::string("nemochonk: ") + what + " (" + std::to_string(v) + ") does not divide" + over(n_cards));
    };
    divides(c.n_head, "attention head count"); divides(c.ssm_groups, "GDP head count"); divides(c.n_vocab, "vocabulary");
    auto load = [&](TensorInfo t, int cut) {   // cut: the dimension this card holds 1 / n_cards of (-1: all of it)
        if (cut >= 0) {
            if (t.ne[cut] % n_cards) throw std::runtime_error("weights: cannot cut " + t.name + over(n_cards));
            t.ne[cut] /= n_cards;
        }
        if (router_bf16 && t.type == GGML_TYPE_F32 && t.name.find(".ffn_gate_inp.weight") != std::string::npos) {
            t.type = GGML_TYPE_BF16;
        }
        const size_t elem_b = (t.type == GGML_TYPE_BF16 || t.type == GGML_TYPE_F16) ? 2u : 4u;
        const size_t n = nemochonk_is_mat(t) ? v4_layout(t.type, t.ne[0], t.ne[1], t.ne[2] * t.ne[3]).bytes
                                             : (size_t) t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3] * elem_b;
        p.weights += ((n + 255) & ~(size_t) 255) + 256;
    };
    const char * sle = env_set("G9_NEMO_SHARD_LAT");
    const bool shard_lat = sle ? (atoi(sle) != 0 || strcmp(sle, "up") == 0) : (vcap.vram_tight || vcap.nemo_pf_slim_level >= 2);
    // weights: Weights::load with v4_layout for every matrix; the sliced ssm_conv1d of a split has a buffer of its own
    for (auto & t0 : f.tensors()) {
        if (t0.name == "token_embd.weight") continue;   // embedded on the host
        const int b = blk_index(t0.name);
        if (b >= c.n_layer) continue;                   // the MTP block comes from its own file, below
        if (t0.name.find("ffn_up_exps") != std::string::npos || t0.name.find("ffn_down_exps") != std::string::npos) {
            if (b >= 0 && c.ffn_exp[b] > 0 && t0.type != GGML_TYPE_MXFP4)   // refused here, not after minutes of loading
                throw std::runtime_error("nemochonk: expected MXFP4 experts, " + t0.name + " is " + type_name(t0.type));
            continue;
        }
        if (n_cards >= 2 && t0.name.find("ssm_conv1d") != std::string::npos) continue;
        load(t0, n_cards >= 2 ? nemo_cut(c, t0, shard_lat) : -1);
    }
    if (mtp) {   // the MTP block without its experts, cut as a trunk layer's (the constructor's `mslice`)
        GGUFFile m;
        m.open(o.mtp_path);
        for (auto & t : m.tensors()) {
            if (blk_index(t.name) != c.n_layer || t.name.find("_exps.") != std::string::npos) continue;
            auto is = [&](const char * n) { return t.name.find(n) != std::string::npos; };
            load(t, n_cards < 2 ? -1 : is(".attn_q.weight") || is(".ffn_up_shexp.weight") ? 1 : is(".attn_output.weight") || is(".ffn_down_shexp.weight") ? 0 : -1);
        }
    }
    const size_t D = c.n_embd, hd = c.head_dim, KU = c.n_expert_used, NE = c.n_expert, LAT = c.moe_latent, P = c.ssm_householder;
    const size_t ff = ff_full / n_cards, gh = c.ssm_groups / n_cards, gi = c.ssm_inner / n_cards, conv = c.gdp_conv_dim() / n_cards;
    const size_t aq = (size_t) (c.n_head / n_cards) * hd, iq = (size_t) c.idx_heads * c.idx_dim;
    const size_t n_attn = c.n_attn_layers(), n_gdp = c.n_layer - n_attn, n_moe = c.n_moe_layers();
    if (n_cards >= 2) p.weights += n_gdp * conv * 4 * 4;

    // K and V rows (o.kv; 0 in HBM2 when G9_NEMO_KV_HOST=1) and indexer keys (f16 or G9_NEMO_IK_Q8=1; 0 in HBM2 when G9_NEMO_IK_HOST=1),
    // for the trunk's Sparse-MQA layers and the MTP block; plus the decode step's indexer scores (fp32)
    const size_t kv_tok = vcap.nemo_kv_host ? 0u : 2 * kv_rotor_row_bytes(o.kv, (int) hd);
    const size_t ik_tok = vcap.nemo_ik_host ? 0u : (vcap.nemo_ik_q8 ? 136u : (size_t) c.idx_dim * 2);
    p.per_token = (n_attn + (mtp ? 1u : 0u)) * (kv_tok + ik_tok);
    p.per_token_all = 4;
    // recurrent state: 3 rows of the convolution, the delta product's v x k a head
    p.per_slot = n_gdp * 3 * conv * 4 + n_gdp * gh * c.ssm_v_dim() * c.ssm_state * 4;

    size_t max_k = std::max(D, ff);
    for (int ffd : c.ffn_dense) max_k = std::max(max_k, (size_t) (ffd / n_cards));
    size_t w = 0;   // fp32 / int32 values of one decoded token
    w += 3 * D + 3 * D;                                    // streams; cur, shortcut, tmp_embd
    w += 2 * conv + gi + gh + gh * P + gi;                 // qkv, mixed, gdp_gate, gdp_alpha, gdp_beta, gdp_out
    w += 2 * aq + 2 * hd;                                  // attn_q, attn_out, attn_k, attn_v
    w += c.idx_dim + D + iq + c.idx_heads + c.idx_topk;    // idx_ik, idx_qn, idx_iq, idx_iw, idx_topk
    w += max_k + NE + 2 * KU;                              // dense_h, router_logits, exp_ids, exp_wts
    w += 2 * LAT + KU * ff + KU * LAT + ff + 2 * D;        // lat_in, lat_norm, moe_h, moe_part, sh_h, sh_out, lat_up_out
    w += c.n_vocab / n_cards + 2 * 64;                     // logits, argmax_v, argmax_i
    p.fixed = w * 4 + q8_bytes((int64_t) max_k) + (1 + std::max<size_t>(1, vmax)) * sizeof(int);   // q8_buf; d_pos, d_xchg_seq
    if (o.kv != KvQuantType::F16) {   // the fp16 rows of the first and the latest tokens, K and V of every attention layer
        KvRotorCache kc;
        kc.type = o.kv; kc.D = (int) hd;
        p.fixed += n_attn * 2 * kv_rotor_window_bytes(kc);
    }
    if (vmax) {   // verify_n: v_logits; v_hist, v_alpha, v_beta; the recurrent state before the pass (v_bak_*); v_ref
        p.fixed += vmax * (c.n_vocab / n_cards) * 4 + n_gdp * vmax * (conv + gh + gh * P) * 4 + p.per_slot + n_gdp * 3 * sizeof(float *);
    }
    if (vmax || mtp) p.fixed += q8_bytes((int64_t) (mtp ? std::max(max_k, 2 * D) : max_k)) * std::max(vmax, mtp ? NEMO_MTP_COLS : 0);   // v_q8
#ifdef G9_GFX900
    p.fixed += (size_t) (MV9_K / 32 + 16) * mv9_lpb(MV9_COLS) * 64 + MB + 64 * 64 * 18;   // Mv9Buf::alloc
#endif
    size_t u = 0;   // values a token of the prefill chunk
    u += D + 3 * D + 3 * D;                                // pf_emb, pf_streams, pf_cur, pf_shortcut, pf_tmp
    u += gh * c.ssm_state * (1 + P) + gi * P + conv;       // pf_q, pf_k, pf_v, pf_mixed
    u += gi + gh + gh * P + gi;                            // pf_gate, pf_alpha, pf_beta, pf_gdp_out
    u += 2 * aq + 2 * hd;                                  // pf_aq, pf_aout, pf_ak, pf_av
    u += c.idx_dim + D + iq + c.idx_heads + c.idx_topk;    // pf_ik, pf_qn, pf_iq, pf_iw, pf_topk_all
    u += max_k + NE + 2 * KU;                              // pf_dense_h, pf_rlogits, pf_ids, pf_wts
    u += KU * ff + KU * LAT + 3 * LAT;                     // pf_moe_h, pf_moe_part, pf_lat_in, pf_lat_sum, pf_lat_norm
    u += ff + 2 * D;                                       // pf_sh_h, pf_sh_out, pf_lat_up
    const size_t U = std::max<size_t>(std::max(1, n_ubatch), vmax);
    if (mtp) p.fixed += (U * D + D + NEMO_MTP_COLS * 3 * D + c.n_vocab / n_cards) * 4;   // mt_h, mt_hin, mt_eh, mt_x, mt_logits
    const size_t pf_bytes = vcap.nemo_pf_slim ? (U * u * 4 / 2) : (U * u * 4);
    p.fixed += pf_bytes + (U * KU + NE) * 18 * sizeof(int) + 4 * MB;   // pf_grps (18 ints), pf_scores (capped at 4 MiB)
    p.fixed += (n_moe + mtp) * NE * (2 * sizeof(uint8_t *) + (rank == 0 ? sizeof(uint32_t) : 0));   // d_up_ptrs, d_dn_ptrs, d_hits
    const int n_pool = nemo_pool_layers(c, o, vcap);
    const size_t nemo_margin = vram_cap_nemo_margin_bytes(vcap);
    const int hot = nemo_pool_set() ? nemo_experts_hbm(c, n_cards, 0, n_pool, nemo_margin) : 0;
    const size_t slab = nemo_expert_bytes(c, n_cards);
    p.weights += (size_t) n_pool * hot * slab;
    p.fixed += nemo_staged() ? NEMO_STAGE_RESERVE : nemo_margin;
    // Auto-fit must leave room for one cold layer, even with no hot pool.
    if (nemo_staged() && (hot < c.n_expert || n_pool < n_moe + mtp))
        p.fixed += (size_t) c.n_expert * slab;
    return p;
}

std::vector<int> fit_nemo_devs(int n_dev) {   // as choose_devs()
    const char * rs = env_set("G9_RSPLIT");
    if (!rs) return n_dev >= 2 ? std::vector<int>{0, 1} : std::vector<int>{0};
    return parse_cards("G9_RSPLIT", rs, n_dev, dup_devs_ok(), 1);
}

FitCards fit_nemo_cards(const GGUFFile & f, const NemoChonkConfig & c, int n_ubatch, int n_dev, const FitRoom & room, const FitNemoOpts & o) {
    const std::vector<int> devs = fit_nemo_devs(n_dev);
    FitCards r;
    const int n = (int) devs.size();
    if (n > 1) r.kind = "tensor split";
    add_rank(r, devs[0], 0, n > 1 ? rank_name(0) : "one card", fit_nemo_est(f, c, n_ubatch, 0, n, o));
    if (n > 1) {
        const FitPlan p = fit_nemo_est(f, c, n_ubatch, 1, n, o);   // the ranks past 0 hold the same
        for (int k = 1; k < n; ++k) add_rank(r, devs[k], k, rank_name(k), p);
    }
    for (FitCard & x : r.c) room(x.dev, x.p);
    return r;
}

FitNemoExperts fit_nemo_experts(const NemoChonkConfig & c, const FitCards & fc, int n_ctx, const FitNemoOpts & o) {
    const VramCapCfg vcap = vram_cap_cfg();
    FitNemoExperts e;
    e.n_moe = nemo_pool_layers(c, o, vcap); e.n_expert = c.n_expert; e.set = nemo_pool_set();
    const int n_cards = std::max(1, fc.n_ranks());
    const bool staged = nemo_staged();
    const bool cold_mtp = e.n_moe < c.n_moe_layers() + !o.mtp_path.empty();
    const size_t scratch = (size_t) e.n_expert * nemo_expert_bytes(c, n_cards);
    const size_t nemo_margin = vram_cap_nemo_margin_bytes(vcap);
    const size_t margin = staged ? NEMO_STAGE_RESERVE + scratch : nemo_margin;
    size_t left = SIZE_MAX;   // the least a rank has free once all but the experts is allocated
    if (!e.set) for (const FitCard & x : fc.c) {
        const size_t k = std::max<size_t>(1, x.ranks.size());   // ranks on the card, each with its margin
        const size_t used = x.p.need(n_ctx, 1) - k * margin;
        left = std::min(left, x.p.free > used ? (x.p.free - used) / k : 0);
    }
    e.hbm = nemo_experts_hbm(c, n_cards, left, e.n_moe, nemo_margin);
    const size_t layer = (size_t) e.n_moe * nemo_expert_bytes(c, n_cards);
    if (staged && !e.set && layer) {
        const size_t budget = left < margin ? 0 : nemo_stage_budget(left, left, layer * e.n_expert, scratch, cold_mtp);
        e.hbm = (int) std::min<size_t>(e.n_expert, budget / layer);
    }
    e.hbm_bytes = (size_t) e.hbm * layer;
    e.gtt_bytes = e.hbm < e.n_expert ? (size_t) (e.n_expert - e.hbm + 1) * layer : 0;   // and a spare slot a layer for the swaps
    e.gtt_bytes += (size_t) (c.n_moe_layers() + !o.mtp_path.empty() - e.n_moe) * e.n_expert * nemo_expert_bytes(c, n_cards);   // G9_NEMO_MTP_GTT
    return e;
}

int fit_nemo_ctx(const GGUFFile & f, const NemoChonkConfig & c, int n_ubatch, int n_ctx, bool ctx_given, const std::string & model_path,
                 const FitNemoOpts & o) {
    int nd = 0;
    G9_CK(hipGetDeviceCount(&nd));
    const FitCards fc = fit_nemo_cards(f, c, n_ubatch, nd, fit_room_gpu, o);
    const int cap = c.n_ctx_train > 0 ? c.n_ctx_train : n_ctx;
    if (n_ctx > cap) fprintf(stderr, "fit: --ctx %d is more than the model was trained for: using %d\n", n_ctx, cap);
    if (fc.c.size() > 1)
        for (const FitCard & x : fc.c)
            fprintf(stderr, "fit: %s: card %d (%s): weights %.1f GB, KV %.1f KiB a token, %.1f GB free (most that fits: --ctx %d)\n", fc.kind, x.dev, x.role.c_str(),
                    gb(x.p.weights), (x.p.per_token + x.p.per_token_all) / 1024.0, gb(x.p.free), std::min(cap, x.p.max_ctx(1)));
    const bool pool = nemo_pool_set();
    std::string what;
    if (pool) what += "a smaller G9_EXP_CACHE_PCT / G9_EXP_CACHE_GB (unset: the experts take only what is left), ";
    if (fc.n_ranks() == 1 && nd >= 2) what += "G9_RSPLIT=0,1 to split it over two cards, ";
    if (o.kv == KvQuantType::F16) what += "--kv q8_0 or rotor4 (smaller KV cache), ";
    if (nemo_vmax(o)) what += "--mtp 0 (no drafts), ";
    if (n_ubatch > 32) what += "G9_NEMO_UB=32 (smaller prefill buffers), ";
    FitHints h;
    h.model = "  Try " + what + (what.empty() ? "to close" : "or close") + " other programs using the GPU.";
    h.ctx = "\n  To make room: " + what + (what.empty() ? "" : "or ") + "close other programs using the GPU.";
    const int ctx = fit_ctx_hints(fc.c[fc.tight(1)].p, std::min(n_ctx, cap), ctx_given, 1, model_path, h);
    const FitNemoExperts e = fit_nemo_experts(c, fc, ctx, o);
    const double G = (double) (1ULL << 30);
    fprintf(stderr, "fit: experts at --ctx %d: about %d of %d a layer in HBM2 (%.1f%%%s), %.2f GiB HBM2 + %.2f GiB %s a %s\n", ctx,
            e.hbm, e.n_expert, e.pct(), pool ? ", set by G9_EXP_CACHE_*" : "", e.hbm_bytes / G, e.gtt_bytes / G, nemo_staged() ? "pageable host memory" : "pinned host memory (GTT)", fc.n_ranks() > (int) fc.c.size() ? "rank" : "card");
    return ctx;
}

int fit_ctx(const FitPlan & p, int n_ctx, bool ctx_given, int n_slots, const std::string & model_path) {
    FitHints h;
    h.model = p.ink ? "  Try a smaller quant (an IQ3_S file of Inkling 2 Mini needs about 13 GB), or close other programs using the GPU."
                    : "  Try a smaller quant (on a 16 GB card: an IQ3_XXS or IQ2_S file of Qwen3.8-27B), --mtp 0 to leave the\n"
                      "  MTP head off, or close other programs using the GPU.";
    if (!p.ink) h.ctx = "\n  --kv q8_0 halves the KV cache, and fewer --slots need less.";
    return fit_ctx_hints(p, n_ctx, ctx_given, n_slots, model_path, h);
}

static int fit_ctx_hints(const FitPlan & p, int n_ctx, bool ctx_given, int n_slots, const std::string & model_path, const FitHints & hints) {
    const int mx = p.max_ctx(n_slots);
    // what G9_CKPT_VRAM=0 would give back (the server's VRAM checkpoints), as a hint when the fit is short
    FitPlan p0 = p;
    p0.per_slot -= p.ckpt_vram; p0.ckpt_vram = 0;
    const int mx0 = p.ckpt_vram ? p0.max_ctx(n_slots) : mx;
    char ck[256] = "";
    if (mx0 > mx)
        snprintf(ck, sizeof ck, "\n  G9_CKPT_VRAM=0 keeps the server's prompt checkpoints in host RAM instead (%.1f GB of VRAM; restores take\n"
                                "  ~11 ms instead of 0.4 ms): then --ctx %d fits.", gb((size_t) n_slots * p.ckpt_vram), mx0);
    const std::string name = model_path.substr(model_path.find_last_of('/') + 1);
    if (mx < 4096) {
        char b[1024];
        snprintf(b, sizeof b,
                 "%s does not fit on this card: it needs %.1f GB with a minimal context (weights %.1f GB) and %.1f GB is free (of %.1f GB).\n%s",
                 name.c_str(), gb(p.need(4096, n_slots)), gb(p.weights), gb(p.free), gb(p.total), hints.model.c_str());
        throw std::runtime_error(std::string(b) + (mx0 >= 4096 ? ck : ""));
    }
    auto summary = [&](int ctx) {
        fprintf(stderr, "fit: weights %.1f GB + buffers %.1f GB + KV %.0f KiB a token x %d tokens%s: %.1f of %.1f GB free (most that fits: --ctx %d)\n",
                gb(p.weights), gb(p.fixed + (size_t) n_slots * p.per_slot), (p.per_token + p.per_token_all) / 1024.0, ctx,
                n_slots > 1 ? " x slots" : "", gb(p.need(ctx, n_slots)), gb(p.free), mx);
    };
    const auto left = [&](int ctx) { const size_t n = p.need(ctx, n_slots); fit_left = p.free > n ? p.free - n : 0; };
    if (p.need(n_ctx, n_slots) <= p.free) { summary(n_ctx); left(n_ctx); return n_ctx; }
    if (!ctx_given) {
        left(mx);
        summary(mx);
        fprintf(stderr, "fit: --ctx %d does not fit in %.1f GB free; using --ctx %d (the most that fits%s)\n", n_ctx, gb(p.free), mx,
                n_slots > 1 ? ", per slot" : "");
        if (*ck) fprintf(stderr, "fit:%s\n", ck + 1);
        return mx;
    }
    char b[1024];
    snprintf(b, sizeof b,
             "--ctx %d does not fit: it needs %.1f GB and %.1f GB is free (of %.1f GB). The most that fits is --ctx %d%s.%s",
             n_ctx, gb(p.need(n_ctx, n_slots)), gb(p.free), gb(p.total), mx, n_slots > 1 ? " per slot" : "", hints.ctx.c_str());
    throw std::runtime_error(std::string(b) + ck);
}

void vram_limit_from_env() {   // every visible card (a split uses several)
    const char * e = getenv("G9_VRAM_LIMIT_GB");
    if (!e || !*e) return;
    int nd = 0, prev = 0;
    G9_CK(hipGetDeviceCount(&nd));
    G9_CK(hipGetDevice(&prev));
    for (int d = 0; d < nd; ++d) {
        G9_CK(hipSetDevice(d));
        const size_t lim = (size_t) (atof(e) * 1073741824.0), tot = device_total_bytes(), fr = device_free_bytes();   // a "16 GB" card is 16 GiB
        if (lim >= tot) continue;
        const size_t ballast = std::min(tot - lim, fr);
        void * p = nullptr;
        G9_CK(hipMalloc(&p, ballast));   // held for the life of the process
        fprintf(stderr, "G9_VRAM_LIMIT_GB=%s: card %d: %.1f GB set aside, %.1f GB left free\n", e, d, gb(ballast), gb(device_free_bytes()));
    }
    G9_CK(hipSetDevice(prev));
}

void print_vram_use(const char * tool) {
    const size_t fr = device_free_bytes(), tot = device_total_bytes();
    const char * e = getenv("G9_VRAM_LIMIT_GB");
    const size_t lim = e && *e ? std::min<size_t>((size_t) (atof(e) * 1073741824.0), tot) : tot;
    fprintf(stderr, "%s: VRAM %.1f of %.1f GB in use\n", tool, gb(lim > fr ? lim - fr : 0), gb(lim));
    // layer split: the line above is the home card (current); every other card on its own line (audit2-split finding 4)
    const char * sp = env_set("G9_SPLIT");
    int cur = -1, nd = 0;
    std::vector<int> devs;
    if (!sp || !int_list(std::string(sp).substr(0, strcspn(sp, ":")), devs) || hipGetDevice(&cur) != hipSuccess || hipGetDeviceCount(&nd) != hipSuccess) return;
    for (size_t i = 0; i < devs.size(); ++i) {
        const int d = devs[i];
        if (d >= nd || d == cur || std::find(devs.begin(), devs.begin() + i, d) != devs.begin() + i) continue;
        FitPlan p;
        fit_room_gpu(d, p);
        const size_t lim2 = e && *e ? std::min<size_t>((size_t) (atof(e) * 1073741824.0), p.total) : p.total;
        fprintf(stderr, "%s: VRAM on card %d (layer split%s): %.1f of %.1f GB in use\n", tool, d, devs.size() == 2 ? ", far" : "", gb(lim2 > p.free ? lim2 - p.free : 0), gb(lim2));
    }
}

void print_vram_use(const char * tool, const std::vector<int> & devs) {
    const char * e = getenv("G9_VRAM_LIMIT_GB");
    for (size_t i = 0; i < devs.size(); ++i) {
        const int d = devs[i];
        if (std::find(devs.begin(), devs.begin() + i, d) != devs.begin() + i) continue;   // several ranks on one card
        FitPlan p;
        fit_room_gpu(d, p);
        const size_t lim = e && *e ? std::min<size_t>((size_t) (atof(e) * 1073741824.0), p.total) : p.total;
        fprintf(stderr, "%s: VRAM on card %d: %.1f of %.1f GB in use\n", tool, d, gb(lim > p.free ? lim - p.free : 0), gb(lim));
    }
}

} // namespace g9
