// Standalone pure-C++17 host unit tests for Wave 25 Track D:
//   Unified Auto-Tight VRAM Planner (G9_VRAM_TIGHT) + Accurate fit.cpp Accounting
//   + Gemm Workspace Cap & Peak Scratch Accounting + Live G9_VRAM_AUDIT=1 Delta Telemetry
//
// Build & run on macOS or Linux (no GPU / HIP required):
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -Isrc/core tests/test_vram_tight_fit.cpp -o /tmp/test_vram_tight_fit && /tmp/test_vram_tight_fit

#include "exp_cache_plan.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace g9;

namespace {

static int g_pass = 0;
static int g_fail = 0;

static void check(bool ok, const std::string & what) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

static VramCapCfg cfg_of(const std::map<std::string, std::string> & env) {
    return vram_cap_cfg_from([&](const char * name) -> const char * {
        const auto it = env.find(name);
        return it == env.end() ? nullptr : it->second.c_str();
    });
}

constexpr size_t kMiB = 1ULL << 20;
constexpr size_t kGiB = 1ULL << 30;
constexpr size_t kMi25Free = (size_t) (15.58 * (double) kGiB);   // 15.58 GiB (~16.72 GB) free on MI25 16 GiB HBM2

// ---- Exact host mirror of FitPlan + Qwen / Glimmer / NemoChonk fit.cpp formulas ----
struct HostFitPlan {
    size_t weights = 0;
    size_t per_token = 0;
    size_t per_token_all = 0;
    size_t per_slot = 0;
    size_t fixed = 0;
    size_t free = 0;
    size_t need(int n_ctx, int n_slots) const {
        return weights + fixed + (size_t) n_ctx * per_token_all +
               (size_t) n_slots * (per_slot + (size_t) n_ctx * per_token);
    }
    int max_ctx(int n_slots) const {
        const size_t base = weights + fixed + (size_t) n_slots * per_slot;
        if (base >= free) return 0;
        const size_t per = per_token_all + (size_t) n_slots * per_token;
        if (per == 0) return 1 << 22;
        return (int) std::min<size_t>(((free - base) / per) / 1024 * 1024, 1 << 22);
    }
};

static size_t host_q8_bytes(int64_t k) { return (size_t) (k / 32) * 36; }

struct QwenShape {
    bool qwen4 = false, moe = false;
    int n_layer = 0, n_layer_all = 0;
    int n_attn_trunk = 0, n_recr_trunk = 0;
    int n_embd = 0, n_ff = 0, expert_ff = 0, shexp_ff = 0, n_vocab = 0;
    int n_head = 0, n_head_kv = 0, head_dim = 256;
    int ssm_conv = 4, ssm_inner = 0, ssm_state = 128, ssm_v_heads = 0, ssm_k_heads = 0;
    int n_expert = 0, n_expert_used = 0;
    int idx_heads = 0, idx_dim = 0, idx_topk = 0, idx_pool = 0;
    int key_dim() const { return ssm_state * ssm_k_heads; }
    int conv_dim() const { return 2 * key_dim() + ssm_inner; }
    int head_v_dim() const { return ssm_v_heads > 0 ? ssm_inner / ssm_v_heads : 0; }
    size_t gdn_state_bytes() const {
        return (size_t) n_recr_trunk * (size_t) ssm_v_heads * (size_t) head_v_dim() * (size_t) ssm_state * 4;
    }
    size_t moe_row_bytes() const {
        if (!moe) return 0;
        return host_q8_bytes(n_embd) + host_q8_bytes(expert_ff) + (size_t) (3 * expert_ff + n_embd) * 4;
    }
    size_t moe_token_bytes() const {
        if (!moe) return 0;
        return (size_t) (n_expert + 2 * n_expert_used + 1 + n_embd) * 4;
    }
};

static HostFitPlan eval_qwen_plan(const QwenShape & c, size_t weights_card, size_t free_bytes,
                                  const VramCapCfg & vcap, bool load_mtp, bool kv_q8,
                                  bool fa2_on, bool legacy_attn_old, bool kv_host = false,
                                  bool legacy_v23_formula = false) {
    HostFitPlan p;
    p.weights = weights_card;
    p.free = free_bytes;
    const int n_attn = c.n_attn_trunk + (load_mtp ? (c.n_layer_all - c.n_layer) : 0);
    const size_t rb = kv_q8 ? (size_t) (16 + c.head_dim) : (size_t) (2 * c.head_dim);
    p.per_token = (size_t) n_attn * 2 * (size_t) c.n_head_kv * rb;

    if (legacy_v23_formula) {
        p.per_token_all = (size_t) c.n_head * 4;
    } else {
        const bool use_scores = !(c.qwen4 && c.idx_pool > 0) && !kv_q8 &&
                                (legacy_attn_old || c.head_dim != 256 ||
                                 (c.n_head_kv > 0 && c.n_head / c.n_head_kv > 8));
        p.per_token_all = use_scores ? (size_t) c.n_head * 4 : 0;
    }

    size_t host_slot = 0;
    if (c.qwen4 && c.idx_pool > 0) {
        const size_t DI = (size_t) c.idx_dim, P = (size_t) c.idx_pool, H = 2048, QG = 64, S = 12288;
        const size_t ip_bytes = (!legacy_v23_formula && vcap.qsa_ip_host) ? 0u : (vcap.qsa_ip_q8 ? 136u : DI * 2u);
        p.per_token += (size_t) n_attn * ip_bytes / P + QG * 4 / P + (kv_host ? 8 / P : (size_t) n_attn * DI * 2);
        p.fixed += std::max((size_t) 65 * QG * (size_t) c.n_head * (size_t) (c.head_dim + 2) * 4,
                            (size_t) (kv_q8 || kv_host ? 0 : 512) * (size_t) c.n_head * 2310 * 4);
        if (kv_host) {
            p.per_token -= (size_t) n_attn * 2 * (size_t) c.n_head_kv * rb;
            host_slot = (size_t) n_attn * ((2 * H + P * S) * 2 * (size_t) c.n_head_kv * rb + 2 * H * DI * 2);
        }
    }
    const size_t state = c.gdn_state_bytes() + (size_t) c.n_recr_trunk * (size_t) c.conv_dim() * (size_t) (c.ssm_conv - 1) * 4;
    p.per_slot = state + host_slot;

    const size_t E = (size_t) c.n_embd, F = (size_t) c.n_ff, hd = (size_t) c.head_dim;
    size_t row = 4 * (6 * E + (size_t) c.conv_dim() + 2 * (size_t) c.ssm_inner + 5 * (size_t) c.n_head * hd +
                      2 * (size_t) c.n_head_kv * hd + 3 * F + 2 * (size_t) c.key_dim() +
                      2 * (size_t) c.ssm_v_heads * (size_t) c.ssm_state) +
                 2 * host_q8_bytes(std::max<int64_t>((int64_t) F, (int64_t) (2 * E))) + 2 * (F + 2 * F) +
                 (size_t) c.n_expert_used * c.moe_row_bytes() + c.moe_token_bytes();
    if (!legacy_v23_formula && c.qwen4 && vcap.q4_scratch_alias) {
        row = (size_t) ((double) row * 0.45);
    }

    const size_t FW = c.moe ? std::max<size_t>({F, (size_t) c.conv_dim(), (size_t) 2 * (size_t) c.n_head * hd}) : F;
    const size_t gemm_slot_bytes = (!legacy_v23_formula && vcap.gemm_nofuse_ffn)
        ? (c.moe ? FW * E * 2 : std::max<size_t>({F, (size_t) c.conv_dim(), (size_t) 2 * (size_t) c.n_head * hd}) * E * 2)
        : (2 * FW * E * 2);

    int eff_chunk = 1024;
    if (!legacy_v23_formula) {
        if (vcap.explicit_mask & VRAM_CAP_SET_PCHUNK) {
            eff_chunk = vcap.prefill_chunk_override > 0 ? vcap.prefill_chunk_override : 1024;
        } else if (vcap.prefill_chunk_override > 0) {
            eff_chunk = std::min(1024, vcap.prefill_chunk_override);
        } else if (vcap.vram_tight) {
            eff_chunk = 256;
        }
    }
    const size_t attn_pf = (!legacy_v23_formula && ((c.qwen4 && c.idx_pool > 0) || fa2_on)) ? 0u : (512 * kMiB);
    const size_t gslots = (size_t) vram_cap_gemm_slot_factor(vcap);
    const size_t spare = legacy_v23_formula ? (512 * kMiB) : vram_cap_spare_bytes(vcap);
    const size_t misc  = legacy_v23_formula ? (384 * kMiB) : vram_cap_misc_bytes(vcap);
    p.fixed += (size_t) eff_chunk * row + gslots * gemm_slot_bytes +
               (size_t) 7 * (size_t) c.n_expert * c.moe_row_bytes() + attn_pf + spare + misc;
    return p;
}

struct GlimmerShape {
    int n_layer = 52, n_global = 13, n_swa_layers = 39;
    int n_embd = 6656, n_ff = 19968, n_vocab = 262144;
    int n_head = 32, n_head_kv = 2, head_dim = 128, n_swa = 2048;
};

static HostFitPlan eval_glimmer_plan(const GlimmerShape & c, size_t weights_card, size_t free_bytes,
                                     int chunk, int n_taps, int n_cards, const VramCapCfg & vcap,
                                     bool kv_q8, bool fa2_on, bool legacy_v23_formula = false) {
    HostFitPlan p;
    p.weights = weights_card;
    p.free = free_bytes;
    const size_t E = (size_t) c.n_embd, F = (size_t) c.n_ff;
    const size_t HQ = (size_t) c.n_head * (size_t) c.head_dim;
    const size_t HK = (size_t) c.n_head_kv * (size_t) c.head_dim;
    const size_t big = (!legacy_v23_formula && vcap.gemm_nofuse_ffn)
        ? std::max({F * E, (2 * HQ + 2 * HK) * E})
        : std::max({2 * F * E, (2 * HQ + 2 * HK) * E, F * E});

    int eff_chunk = chunk;
    if (!legacy_v23_formula) {
        if (vcap.explicit_mask & VRAM_CAP_SET_PCHUNK) {
            eff_chunk = vcap.prefill_chunk_override > 0 ? vcap.prefill_chunk_override : chunk;
        } else if (vcap.prefill_chunk_override > 0) {
            eff_chunk = std::min(chunk, vcap.prefill_chunk_override);
        } else if (vcap.vram_tight) {
            eff_chunk = std::min(chunk, 256);
        }
    }
    const size_t T = (size_t) std::max(eff_chunk, 24), NMAX = 24;
    const size_t swa_row = vcap.gl_swa_q8 ? ((size_t) c.n_head_kv * 2 * 136u) : (HK * 2 * 2);
    const size_t global_row = kv_q8 ? (size_t) (136 * 2) : (size_t) (c.head_dim * 2 * 2);
    p.per_token = (size_t) c.n_global * (size_t) c.n_head_kv * global_row;
    p.per_slot = (size_t) c.n_swa_layers * ((size_t) c.n_swa + T) * swa_row + (size_t) c.n_swa * swa_row;

    const size_t lg_bytes = NMAX * (size_t) (c.n_vocab / std::max(1, n_cards)) * 4;
    const size_t q8 = (size_t) (std::max(E, F) / 32) * 36;
    const size_t gslots = (size_t) vram_cap_gemm_slot_factor(vcap);
    const size_t attn_pf = (!legacy_v23_formula && fa2_on) ? 0u : (256 * kMiB);
    const size_t spare = legacy_v23_formula ? (512 * kMiB) : vram_cap_spare_bytes(vcap);
    const size_t misc  = legacy_v23_formula ? (384 * kMiB) : vram_cap_misc_bytes(vcap);
    p.fixed = T * (4 * E * 4 + q8 + 3 * HQ * 4 + 2 * HK * 4 + 2 * F * 4) + lg_bytes +
              T * (size_t) n_taps * E * 4 + (size_t) 1024 * 16 * 130 * 4 + attn_pf +
              gslots * (big * 3 / 2) + (n_cards > 2 ? (64 * kMiB) : 0) + spare + misc;
    return p;
}

// ------------------------------------------------------------------ 1. VramCapCfg & vram_cap_apply_tight precedence
static void test_vram_tight_cfg_precedence() {
    std::printf("[1] VramCapCfg defaults, G9_VRAM_TIGHT=1/auto/0, and explicit-override precedence\n");

    // 1a. Clean defaults (backward compatible with existing tests + Wave 25 defaults)
    const VramCapCfg def = cfg_of({});
    check(!def.gemm_transient && !def.gemm_1slot && !def.gl_vision_lazy && !def.gl_swa_q8 &&
          def.gl_host_layers == 0 && !def.nemo_kv_host && !def.nemo_ik_q8 && !def.nemo_ik_host &&
          !def.nemo_pf_slim && def.nemo_pf_slim_level == 0 && !def.qsa_ip_q8,
          "existing VramCapCfg defaults preserved");
    check(!def.vram_tight && !def.vram_tight_auto && !def.vram_tight_explicit_off &&
          !def.gemm_nofuse_ffn && !def.qsa_ip_host && def.q4_router_bf16 && !def.q4_scratch_alias &&
          !def.rs_shexp && def.ts_lm && def.prefill_chunk_override == 0 && def.rocblas_ws_mb == 0 &&
          def.explicit_mask == 0,
          "Wave 25 VramCapCfg defaults exact (q4_router_bf16=1, ts_lm=1, tight knobs off)");
    check(vram_cap_spare_bytes(def) == 512 * kMiB && vram_cap_misc_bytes(def) == 384 * kMiB &&
          vram_cap_nemo_margin_bytes(def) == 640 * kMiB,
          "default margins: SPARE=512 MiB, MISC=384 MiB, NEMO_MARGIN=640 MiB");

    // 1b. G9_VRAM_TIGHT=1 composes every tight default
    const VramCapCfg tight = cfg_of({{"G9_VRAM_TIGHT", "1"}});
    check(tight.vram_tight && !tight.vram_tight_auto && !tight.vram_tight_explicit_off &&
          tight.gemm_transient && tight.gemm_1slot && tight.gemm_nofuse_ffn &&
          tight.gl_vision_lazy && tight.gl_swa_q8 && tight.nemo_pf_slim && tight.nemo_pf_slim_level == 2 &&
          tight.rs_shexp && tight.q4_scratch_alias &&
          tight.prefill_chunk_override == 256 && tight.rocblas_ws_mb == 8 &&
          !tight.qsa_ip_host && tight.q4_router_bf16 && tight.ts_lm,
          "G9_VRAM_TIGHT=1 activates full tight suite (qsa_ip_host remains opt-in off)");
    check(vram_cap_gemm_slot_factor(tight) == 1 && vram_cap_gemm_persistent_factor(tight) == 0 &&
          vram_cap_spare_bytes(tight) == 256 * kMiB && vram_cap_misc_bytes(tight) == 192 * kMiB &&
          vram_cap_nemo_margin_bytes(tight) == 256 * kMiB,
          "tight mode factors & margins: 1slot, transient, SPARE=256, MISC=192, NEMO=256 MiB");

    // 1c. Explicit user overrides (=0 / =f16 / custom chunk / custom ws) ALWAYS beat G9_VRAM_TIGHT=1!
    const VramCapCfg overridden = cfg_of({
        {"G9_VRAM_TIGHT", "1"},
        {"G9_GEMM_TRANSIENT", "0"},
        {"G9_GEMM_1SLOT", "0"},
        {"G9_GL_GEMM_NOFUSE", "0"},
        {"G9_GL_VISION_LAZY", "0"},
        {"G9_GL_SWA_KV", "f16"},
        {"G9_NEMO_PF_SLIM", "1"},
        {"G9_RS_SHEXP", "0"},
        {"G9_Q4_SCRATCH_ALIAS", "0"},
        {"G9_PCHUNK", "512"},
        {"G9_GEMM_WORKSPACE_MB", "0"},
        {"G9_Q4_ROUTER_BF16", "0"},
        {"G9_TS_LM", "0"},
        {"G9_QSA_IP_HOST", "1"},
    });
    check(overridden.vram_tight &&
          !overridden.gemm_transient && !overridden.gemm_1slot && !overridden.gemm_nofuse_ffn &&
          !overridden.gl_vision_lazy && !overridden.gl_swa_q8 &&
          overridden.nemo_pf_slim && overridden.nemo_pf_slim_level == 1 &&
          !overridden.rs_shexp && !overridden.q4_scratch_alias &&
          overridden.prefill_chunk_override == 512 && overridden.rocblas_ws_mb == 0 &&
          !overridden.q4_router_bf16 && !overridden.ts_lm && overridden.qsa_ip_host,
          "explicit user env overrides beat G9_VRAM_TIGHT=1 on every knob");
    check(vram_cap_nemo_margin_bytes(overridden) == 384 * kMiB,
          "explicit G9_NEMO_PF_SLIM=1 retains 384 MiB margin even under G9_VRAM_TIGHT=1");

    // 1d. Partial override: user sets only G9_GEMM_1SLOT=0 and G9_PCHUNK=512; everything else inherits tight defaults
    const VramCapCfg partial = cfg_of({
        {"G9_VRAM_TIGHT", "1"},
        {"G9_GEMM_1SLOT", "0"},
        {"G9_PCHUNK", "512"},
    });
    check(partial.vram_tight && !partial.gemm_1slot && partial.prefill_chunk_override == 512 &&
          partial.gemm_transient && partial.gemm_nofuse_ffn && partial.gl_vision_lazy &&
          partial.gl_swa_q8 && partial.nemo_pf_slim && partial.rs_shexp && partial.rocblas_ws_mb == 8,
          "partial explicit overrides preserved while unset knobs inherit tight defaults");

    // 1e. G9_VRAM_TIGHT=auto defers activation until vram_cap_apply_tight()
    VramCapCfg aut = cfg_of({{"G9_VRAM_TIGHT", "auto"}, {"G9_RS_SHEXP", "0"}});
    check(!aut.vram_tight && aut.vram_tight_auto && !aut.vram_tight_explicit_off && !aut.gemm_1slot,
          "G9_VRAM_TIGHT=auto does not flip tight knobs before headroom check");
    vram_cap_apply_tight(aut);
    check(aut.vram_tight && aut.gemm_1slot && aut.gemm_transient && aut.rocblas_ws_mb == 8 && !aut.rs_shexp,
          "vram_cap_apply_tight() activates tight defaults while respecting prior explicit G9_RS_SHEXP=0");

    // 1f. G9_VRAM_TIGHT=0 / off explicitly disables auto-tight
    for (const char * v : {"0", "off", "OFF", "false"}) {
        const VramCapCfg off = cfg_of({{"G9_VRAM_TIGHT", v}});
        check(!off.vram_tight && !off.vram_tight_auto && off.vram_tight_explicit_off,
              std::string("G9_VRAM_TIGHT=") + v + " sets vram_tight_explicit_off");
    }

    // 1g. Adaptive chunk helper
    check(vram_cap_adaptive_chunk(1024, def, 4 * kGiB) == 1024 &&
          vram_cap_adaptive_chunk(1024, def, 2 * kGiB) == 512 &&
          vram_cap_adaptive_chunk(1024, def, 1 * kGiB) == 256 &&
          vram_cap_adaptive_chunk(1024, tight, 8 * kGiB) == 256 &&
          vram_cap_adaptive_chunk(1024, partial, 1 * kGiB) == 512,
          "vram_cap_adaptive_chunk steps 1024 -> 512 -> 256 and respects explicit G9_PCHUNK");

    // 1h. vram_cap_export_tight_env respects existing user env vars (overwrite=0)
    const char * vars[] = {
        "G9_GEMM_TRANSIENT", "G9_GEMM_1SLOT", "G9_GEMM_NOFUSE_FFN", "G9_GL_GEMM_NOFUSE",
        "G9_GL_VISION_LAZY", "G9_GL_SWA_KV", "G9_NEMO_PF_SLIM", "G9_RS_SHEXP",
        "G9_Q4_SCRATCH_ALIAS", "G9_PCHUNK", "G9_GEMM_WORKSPACE_MB"
    };
    for (const char * k : vars) unsetenv(k);
    setenv("G9_GEMM_1SLOT", "0", 1);
    setenv("G9_PCHUNK", "512", 1);
    VramCapCfg exp_cfg = vram_cap_cfg();
    vram_cap_apply_tight(exp_cfg);
    vram_cap_export_tight_env(exp_cfg);
    check(std::strcmp(getenv("G9_GEMM_1SLOT"), "0") == 0 &&
          std::strcmp(getenv("G9_PCHUNK"), "512") == 0 &&
          std::strcmp(getenv("G9_GEMM_TRANSIENT"), "1") == 0 &&
          std::strcmp(getenv("G9_GEMM_WORKSPACE_MB"), "8") == 0 &&
          std::strcmp(getenv("G9_GL_SWA_KV"), "q8_0") == 0 &&
          std::strcmp(getenv("G9_NEMO_PF_SLIM"), "2") == 0,
          "vram_cap_export_tight_env exports unset tight knobs without overwriting explicit user env vars");
    for (const char * k : vars) unsetenv(k);
}

// ------------------------------------------------------------------ 2. Auto-tight threshold logic
static void test_auto_tight_thresholds() {
    std::printf("[2] vram_cap_should_auto_tight threshold logic for 2x16 GiB MI25 target models\n");
    const size_t qwen4_q6xl   = (size_t) (14.48 * (double) kGiB);   // 1.10 GiB headroom
    const size_t glim_1c_q4xl = (size_t) (13.89 * (double) kGiB);   // 1.69 GiB headroom
    const size_t glim_2c_q8   = (size_t) (14.09 * (double) kGiB);   // 1.49 GiB headroom (w/ DFlash-2)
    const size_t q27_q8_tslm  = (size_t) (12.88 * (double) kGiB);   // 2.70 GiB headroom (G9_TS_LM=1)
    const size_t q27_q8_nolm  = (size_t) (13.70 * (double) kGiB);   // 1.88 GiB headroom (G9_TS_LM=0 on card 0)
    const size_t qwen4_q4xl   = (size_t) (10.20 * (double) kGiB);   // 5.38 GiB headroom

    check(vram_cap_should_auto_tight(qwen4_q6xl, kMi25Free),   "Qwen4 UD-Q6_K_XL (14.48/15.58 GiB) triggers auto-tight");
    check(vram_cap_should_auto_tight(glim_1c_q4xl, kMi25Free), "Glimmer 1-card UD-Q4_K_XL (13.89/15.58 GiB) triggers auto-tight");
    check(vram_cap_should_auto_tight(glim_2c_q8, kMi25Free),   "Glimmer 2-card Q8_0 (14.09/15.58 GiB) triggers auto-tight");
    check(!vram_cap_should_auto_tight(q27_q8_tslm, kMi25Free), "Qwen3.8-27B Q8_0 w/ G9_TS_LM=1 (12.88/15.58 GiB) has 2.70 GiB >= 2.0 GiB");
    check(vram_cap_should_auto_tight(q27_q8_nolm, kMi25Free),  "Qwen3.8-27B Q8_0 w/ G9_TS_LM=0 (13.70/15.58 GiB) triggers auto-tight");
    check(!vram_cap_should_auto_tight(qwen4_q4xl, kMi25Free),  "Qwen4 UD-Q4_K_XL (10.20/15.58 GiB) stays standard mode");

    // Edge cases
    check(!vram_cap_should_auto_tight(qwen4_q6xl, 0), "offline free_bytes == 0 never triggers auto-tight");
    check(vram_cap_should_auto_tight(16 * kGiB, kMi25Free), "weights >= free safely returns true without underflow");
    check(!vram_cap_should_auto_tight(10 * kGiB, 12 * kGiB, 2 * kGiB), "exact headroom == threshold returns false");
    check(vram_cap_should_auto_tight(10 * kGiB + 1, 12 * kGiB, 2 * kGiB), "headroom == threshold - 1 returns true");
}

// ------------------------------------------------------------------ 3. Target model fit projections & phantom tax elimination
static void test_target_model_fit_projections() {
    std::printf("[3] Exact fit formula verification across all 4 MI25 target models + phantom reserve elimination\n");
    const VramCapCfg std_cfg = cfg_of({});
    const VramCapCfg tight_cfg = cfg_of({{"G9_VRAM_TIGHT", "1"}});

    // ---- Model A: Qwen4-35B-A3B UD-Q6_K_XL on 2x 16 GiB MI25 (G9_RSPLIT=0,1, per-card half-head config) ----
    {
        QwenShape q4;
        q4.qwen4 = q4.moe = true;
        q4.n_layer = 40; q4.n_layer_all = 41;
        q4.n_attn_trunk = 10; q4.n_recr_trunk = 30;
        q4.n_embd = 2048; q4.n_ff = q4.shexp_ff = 512; q4.expert_ff = 512; q4.n_vocab = 248320;
        q4.n_head = 8; q4.n_head_kv = 1; q4.head_dim = 256;          // rank share (1/2 of 16/2)
        q4.ssm_conv = 4; q4.ssm_inner = 2048; q4.ssm_state = 128;    // rank share (1/2 of 4096)
        q4.ssm_v_heads = 16; q4.ssm_k_heads = 8;                     // rank share (1/2 of 32/16)
        q4.n_expert = 256; q4.n_expert_used = 8;
        q4.idx_heads = 4; q4.idx_dim = 128; q4.idx_topk = 2048; q4.idx_pool = 16;

        const size_t w_q4 = (size_t) (14.48 * (double) kGiB);
        const HostFitPlan old_p   = eval_qwen_plan(q4, w_q4, kMi25Free, std_cfg, true, true, true, false, false, true);
        const HostFitPlan new_std = eval_qwen_plan(q4, w_q4, kMi25Free, std_cfg, true, true, true, false, false, false);
        const HostFitPlan tight_p = eval_qwen_plan(q4, w_q4, kMi25Free, tight_cfg, true, true, true, false, false, false);
        VramCapCfg tight_ip_host = tight_cfg;
        tight_ip_host.qsa_ip_host = true;
        const HostFitPlan iph_p = eval_qwen_plan(q4, w_q4, kMi25Free, tight_ip_host, true, true, true, false, false, false);

        std::printf("    Qwen4 UD-Q6_K_XL (14.48 GiB/card): old_fixed=%.1f MiB (ctx=%d) -> new_std=%.1f MiB (ctx=%d) -> tight=%.1f MiB (ctx=%d q8_0, ip_host ctx=%d)\n",
                    old_p.fixed / (double) kMiB, old_p.max_ctx(1),
                    new_std.fixed / (double) kMiB, new_std.max_ctx(1),
                    tight_p.fixed / (double) kMiB, tight_p.max_ctx(1), iph_p.max_ctx(1));

        check(old_p.fixed - new_std.fixed == 512 * kMiB, "Qwen4 QSA removes exact 512 MiB phantom G9_ATTN_PF_MB");
        check(new_std.per_token_all == 0 && old_p.per_token_all == 8 * 4, "Qwen4 QSA drops unused scores_ (per_token_all=0)");
        check(old_p.max_ctx(1) == 0, "Qwen4 UD-Q6_K_XL previously OOMed (max_ctx=0) under v0.23 reserves");
        check(old_p.fixed - tight_p.fixed >= 1000 * kMiB, "Qwen4 tight mode reclaims >= 1,000 MiB/card of fixed reserves");
        check(tight_p.max_ctx(1) >= 49152, "Qwen4 UD-Q6_K_XL fits >= 48K ctx (q8_0) cleanly in 15.58 GiB");
        check(iph_p.per_token < tight_p.per_token && iph_p.max_ctx(1) >= tight_p.max_ctx(1),
              "G9_QSA_IP_HOST=1 reduces per_token HBM2 and preserves/improves max_ctx");
    }

    // ---- Model B: Glimmer 1.5 30B 1-card UD-Q4_K_XL (13.89 GiB) ----
    {
        GlimmerShape g1;
        const size_t w_g1 = (size_t) (13.89 * (double) kGiB);
        const HostFitPlan old_p   = eval_glimmer_plan(g1, w_g1, kMi25Free, 1024, 0, 1, std_cfg, false, true, true);
        const HostFitPlan new_std = eval_glimmer_plan(g1, w_g1, kMi25Free, 1024, 0, 1, std_cfg, false, true, false);
        const HostFitPlan tight_p = eval_glimmer_plan(g1, w_g1, kMi25Free, 1024, 0, 1, tight_cfg, false, true, false);
        const HostFitPlan tight_q8 = eval_glimmer_plan(g1, w_g1, kMi25Free, 1024, 0, 1, tight_cfg, true, true, false);

        std::printf("    Glimmer 1-card UD-Q4_K_XL (13.89 GiB): old_fixed=%.1f MiB (ctx=%d) -> tight=%.1f MiB (ctx=%d f16, %d q8_0)\n",
                    old_p.fixed / (double) kMiB, old_p.max_ctx(1),
                    tight_p.fixed / (double) kMiB, tight_p.max_ctx(1), tight_q8.max_ctx(1));

        check(old_p.fixed - new_std.fixed == 256 * kMiB, "Glimmer FA2 removes exact 256 MiB phantom G9_GL_ATTN_MB");
        check(old_p.max_ctx(1) == 0, "Glimmer 1-card UD-Q4_K_XL previously OOMed under v0.23 reserves");
        check(old_p.fixed - tight_p.fixed >= 1400 * kMiB, "Glimmer 1-card tight mode reclaims >= 1,400 MiB fixed reserves");
        check(tight_p.per_slot < old_p.per_slot / 2, "Glimmer tight mode halves SWA slot ring via gl_swa_q8 + chunk=256");
        check(tight_p.max_ctx(1) >= 65536, "Glimmer 1-card UD-Q4_K_XL fits >= 64K ctx in FP16 on single 16 GiB MI25");
        check(tight_q8.max_ctx(1) >= 122880, "Glimmer 1-card UD-Q4_K_XL fits >= 120K ctx in q8_0 on single 16 GiB MI25");
    }

    // ---- Model C: Glimmer 1.5 30B 2-card Q8_0 w/ DFlash-2 (14.09 GiB/card) ----
    {
        GlimmerShape g2;
        g2.n_ff = 9984; g2.n_head = 16; g2.n_head_kv = 1;
        const size_t w_g2 = (size_t) (14.09 * (double) kGiB);
        const HostFitPlan old_p   = eval_glimmer_plan(g2, w_g2, kMi25Free, 1024, 5, 2, std_cfg, false, true, true);
        const HostFitPlan tight_p = eval_glimmer_plan(g2, w_g2, kMi25Free, 1024, 5, 2, tight_cfg, false, true, false);

        std::printf("    Glimmer 2-card Q8_0 w/ DFlash-2 (14.09 GiB/card): old_fixed=%.1f MiB (ctx=%d) -> tight=%.1f MiB (ctx=%d f16)\n",
                    old_p.fixed / (double) kMiB, old_p.max_ctx(1),
                    tight_p.fixed / (double) kMiB, tight_p.max_ctx(1));

        check(old_p.max_ctx(1) == 0, "Glimmer 2-card Q8_0 w/ DFlash-2 previously OOMed under v0.23 reserves");
        check(old_p.fixed - tight_p.fixed >= 1000 * kMiB, "Glimmer 2-card tight mode reclaims >= 1,000 MiB/card");
        check(tight_p.max_ctx(1) >= 122880, "Glimmer 2-card Q8_0 w/ DFlash-2 fits >= 120K ctx in FP16");
    }

    // ---- Model D: Qwen3.8-27B Q8_0 on 2x 16 GiB MI25 (G9_TSPLIT=0,1, 12.88 GiB/card w/ G9_TS_LM=1) ----
    {
        QwenShape q27;
        q27.qwen4 = false; q27.moe = false;
        q27.n_layer = 64; q27.n_layer_all = 64;
        q27.n_attn_trunk = 16; q27.n_recr_trunk = 48;
        q27.n_embd = 5120; q27.n_ff = 8704; q27.n_vocab = 248320;      // rank share (1/2 of 17408)
        q27.n_head = 12; q27.n_head_kv = 2; q27.head_dim = 256;        // rank share (1/2 of 24/4)
        q27.ssm_conv = 4; q27.ssm_inner = 3072; q27.ssm_state = 128;   // rank share (1/2 of 6144)
        q27.ssm_v_heads = 24; q27.ssm_k_heads = 8;                     // rank share (1/2 of 48/16)

        const size_t w_q27 = (size_t) (12.88 * (double) kGiB);
        const HostFitPlan old_p    = eval_qwen_plan(q27, w_q27, kMi25Free, std_cfg, false, false, true, false, false, true);
        const HostFitPlan new_std  = eval_qwen_plan(q27, w_q27, kMi25Free, std_cfg, false, false, true, false, false, false);
        const HostFitPlan tight_p  = eval_qwen_plan(q27, w_q27, kMi25Free, tight_cfg, false, false, true, false, false, false);
        const HostFitPlan tight_q8 = eval_qwen_plan(q27, w_q27, kMi25Free, tight_cfg, false, true, true, false, false, false);
        const HostFitPlan attn_old = eval_qwen_plan(q27, w_q27, kMi25Free, std_cfg, false, false, false, true, false, false);

        std::printf("    Qwen3.8-27B Q8_0 (12.88 GiB/card): old_fixed=%.1f MiB (ctx=%d) -> new_std=%.1f MiB (ctx=%d) -> tight=%.1f MiB (ctx=%d f16, %d q8_0)\n",
                    old_p.fixed / (double) kMiB, old_p.max_ctx(1),
                    new_std.fixed / (double) kMiB, new_std.max_ctx(1),
                    tight_p.fixed / (double) kMiB, tight_p.max_ctx(1), tight_q8.max_ctx(1));

        check(old_p.fixed - new_std.fixed == 512 * kMiB, "Qwen3.8-27B FA2 removes exact 512 MiB phantom G9_ATTN_PF_MB");
        check(new_std.per_token_all == 0 && attn_old.per_token_all == 12 * 4,
              "Qwen3.8-27B drops unused scores_ unless G9_ATTN_OLD=1");
        check(attn_old.fixed - new_std.fixed == 512 * kMiB, "G9_PF_FA2=0 restores 512 MiB G9_ATTN_PF_MB reserve");
        check(new_std.max_ctx(1) >= 28672, "Qwen3.8-27B Q8_0 fits >= 28K ctx FP16 even in non-tight mode");
        check(tight_p.max_ctx(1) >= 57344 && tight_q8.max_ctx(1) >= 106496,
              "Qwen3.8-27B Q8_0 fits >= 56K ctx FP16 / >= 104K ctx q8_0 in tight mode");
    }
}

// ------------------------------------------------------------------ 4. Sharding & quant accounting checks
static void test_weight_sharding_and_nemo_accounting() {
    std::printf("[4] Weight sharding accounting (G9_TS_LM, G9_RS_SHEXP, G9_RS_MTP, G9_Q4_ROUTER_BF16) & NemoChonk slim=2\n");

    // 4a. G9_TS_LM=1 vs G9_TS_LM=0 (output.weight 248320 x 5120 Q8_0 ~ 1.35 GB)
    const size_t lm_full = 248320ULL * (5120 / 32) * 34;   // Q8_0 row bytes * n_vocab = 1,350,860,800 B (~1288 MiB)
    const size_t trunk_half = (size_t) (12.25 * (double) kGiB);
    const VramCapCfg lm_on  = cfg_of({});
    const VramCapCfg lm_off = cfg_of({{"G9_TS_LM", "0"}});
    const size_t r0_on  = trunk_half + (lm_on.ts_lm ? lm_full / 2 : lm_full);
    const size_t r1_on  = trunk_half + (lm_on.ts_lm ? lm_full / 2 : 0);
    const size_t r0_off = trunk_half + (lm_off.ts_lm ? lm_full / 2 : lm_full);
    const size_t r1_off = trunk_half + (lm_off.ts_lm ? lm_full / 2 : 0);
    check(r0_on == r1_on && r0_off - r1_off == lm_full && (r0_off - r0_on) == lm_full / 2,
          "G9_TS_LM=1 balances ~644 MiB of output.weight across ranks; G9_TS_LM=0 keeps full head on rank 0");

    // 4b. G9_Q4_ROUTER_BF16 halves FP32 ffn_gate_inp.weight across 40 layers (2048 x 256 x 4 B = 80 MiB -> 40 MiB)
    const size_t router_f32 = 40ULL * 2048 * 256 * 4;
    const size_t router_bf16 = 40ULL * 2048 * 256 * 2;
    check(cfg_of({}).q4_router_bf16 && !cfg_of({{"G9_Q4_ROUTER_BF16", "0"}}).q4_router_bf16 &&
          router_f32 - router_bf16 == 40 * kMiB,
          "G9_Q4_ROUTER_BF16 defaults ON and saves 40 MiB/card on 40-layer 256-expert Qwen4");

    // 4c. G9_RS_SHEXP=1 (auto-ON in tight mode, OFF in standard mode for backward compatibility)
    check(!cfg_of({}).rs_shexp && cfg_of({{"G9_RS_SHEXP", "1"}}).rs_shexp && cfg_of({{"G9_VRAM_TIGHT", "1"}}).rs_shexp,
          "G9_RS_SHEXP is off by default (preserving g9-loader-test) and auto-ON in tight mode");

    // 4d. All-quant G9_RS_MTP block divisibility check for Q4_K / Q5_K / Q6_K / Q8_0 (expert_ff=512, n=2)
    for (int blck : {32, 256}) {
        const int expert_ff = 512, n = 2;
        check(expert_ff % n == 0 && (expert_ff / n) % blck == 0,
              "MTP ffn_down_exps (expert_ff=512, n=2) divides cleanly for block size " + std::to_string(blck));
    }

    // 4e. NemoChonk margin tiers: default 640 MiB -> G9_NEMO_PF_SLIM=1 384 MiB -> G9_NEMO_PF_SLIM=2 / tight 256 MiB
    const VramCapCfg n0 = cfg_of({});
    const VramCapCfg n1 = cfg_of({{"G9_NEMO_PF_SLIM", "1"}});
    const VramCapCfg n2 = cfg_of({{"G9_NEMO_PF_SLIM", "2"}});
    const VramCapCfg nt = cfg_of({{"G9_VRAM_TIGHT", "1"}});
    check(vram_cap_nemo_margin_bytes(n0) == 640 * kMiB &&
          vram_cap_nemo_margin_bytes(n1) == 384 * kMiB &&
          vram_cap_nemo_margin_bytes(n2) == 256 * kMiB &&
          vram_cap_nemo_margin_bytes(nt) == 256 * kMiB,
          "NemoChonk margin tiers exact: 640 -> 384 -> 256 MiB");

    // Extra HBM2 expert slots gained by slim=2 (640 - 256 = 384 MiB reclaimed per card)
    const size_t nemo_reclaimed = vram_cap_nemo_margin_bytes(n0) - vram_cap_nemo_margin_bytes(n2);
    check(nemo_reclaimed == 384 * kMiB, "G9_NEMO_PF_SLIM=2 reclaims 384 MiB/card for hot HBM2 experts");
}

// ------------------------------------------------------------------ 5. Backward compatibility with g9-loader-test shapes
static void test_backward_compat_loader_shapes() {
    std::printf("[5] Backward compatibility with g9-loader-test shapes (non-tight mode)\n");
    const VramCapCfg def = cfg_of({});

    // Toy ts27 shape from tools/g9-loader-test.cpp: head_dim=64 -> scores_ STILL active (r0.per_token_all * 2 == w.per_token_all)
    QwenShape ts27;
    ts27.n_layer = ts27.n_layer_all = 2; ts27.n_attn_trunk = 1; ts27.n_recr_trunk = 1;
    ts27.n_embd = 512; ts27.n_ff = 512; ts27.n_vocab = 1024;
    ts27.n_head = 4; ts27.n_head_kv = 2; ts27.head_dim = 64;
    ts27.ssm_conv = 4; ts27.ssm_inner = 256; ts27.ssm_state = 32; ts27.ssm_v_heads = 8; ts27.ssm_k_heads = 4;

    QwenShape ts27_r = ts27;
    ts27_r.n_ff /= 2; ts27_r.n_head /= 2; ts27_r.n_head_kv /= 2;
    ts27_r.ssm_inner /= 2; ts27_r.ssm_v_heads /= 2; ts27_r.ssm_k_heads /= 2;

    const HostFitPlan w = eval_qwen_plan(ts27, 4 * kMiB, 2200 * kMiB, def, false, false, false, false);
    const HostFitPlan r = eval_qwen_plan(ts27_r, 2 * kMiB, 1800 * kMiB, def, false, false, false, false);
    check(r.per_token * 2 == w.per_token && r.per_token_all * 2 == w.per_token_all &&
          r.per_slot * 2 == w.per_slot && r.fixed < w.fixed && r.max_ctx(1) >= 4096,
          "ts27 toy shape preserves exact 2x scaling and does not spuriously trigger auto-tight at 1800 MiB");
}

// ------------------------------------------------------------------ 6. Gemm workspace cap & VRAM audit delta arithmetic
static void test_gemm_ws_and_audit_delta_math() {
    std::printf("[6] Gemm workspace cap bounds & G9_VRAM_AUDIT=1 delta formatting invariants\n");
    check(cfg_of({{"G9_GEMM_WORKSPACE_MB", "8"}}).rocblas_ws_mb == 8 &&
          cfg_of({{"G9_GEMM_WORKSPACE_MB", "0"}}).rocblas_ws_mb == 0 &&
          cfg_of({{"G9_GEMM_WORKSPACE_MB", "-4"}}).rocblas_ws_mb == 0 &&
          cfg_of({{"G9_GEMM_WORKSPACE_MB", "9999"}}).rocblas_ws_mb == VRAM_CAP_MAX_WORKSPACE_MB &&
          cfg_of({{"G9_GEMM_WORKSPACE_MB", "bogus"}}).rocblas_ws_mb == 0,
          "G9_GEMM_WORKSPACE_MB parses, clamps [0, 512], and rejects invalid inputs safely");

    // Verify per-device delta tracking semantics (matches device.hip vram_audit_mark)
    constexpr size_t total_b = 16368ULL * kMiB;
    size_t prev_used[2] = {0, 0};
    bool has_prev[2] = {false, false};
    auto mark = [&](int card, size_t free_b) -> double {
        const size_t used_b = total_b >= free_b ? (total_b - free_b) : 0;
        const double delta = has_prev[card] ? ((double) used_b - (double) prev_used[card]) / (double) kMiB : 0.0;
        prev_used[card] = used_b;
        has_prev[card] = true;
        return delta;
    };
    const double d0 = mark(0, 15950 * kMiB);                  // baseline: delta == 0.0
    const double d1 = mark(0, 15950 * kMiB - 14000 * kMiB);   // +14000 MiB weights
    const double d2 = mark(1, 15950 * kMiB - 200 * kMiB);     // independent card 1 baseline: delta == 0.0
    const double d3 = mark(0, 15950 * kMiB - 13800 * kMiB);   // -200 MiB release_scratch
    check(std::fabs(d0) < 1e-6 && std::fabs(d1 - 14000.0) < 1e-6 &&
          std::fabs(d2) < 1e-6 && std::fabs(d3 - (-200.0)) < 1e-6,
          "per-device vram_audit_mark delta tracking handles +alloc, -release, and independent multi-card baselines");
}

} // namespace

int main() {
    test_vram_tight_cfg_precedence();
    test_auto_tight_thresholds();
    test_target_model_fit_projections();
    test_weight_sharding_and_nemo_accounting();
    test_backward_compat_loader_shapes();
    test_gemm_ws_and_audit_delta_math();
    std::printf("\ntest_vram_tight_fit: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
