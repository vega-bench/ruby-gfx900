// NemoChonk-Nano-95B HBM2 residency reclaim planner, BF16 router helpers, and Mixed-Quant HBM2 Hot-Expert Tier
// (Wave 25 Track F). Pure C++17 host header (no HIP, no ggml headers required), so unit tests run directly on CPU.
//
// Features:
//   1. Exact BF16 router detection, packing, and CPU reference (G9_NEMO_ROUTER_BF16, default 1).
//   2. Tight Slim Prefill (G9_NEMO_PF_SLIM=2 or PF_SLIM=1 + G9_VRAM_TIGHT=1), fractional MTP HBM2 residency
//      (G9_NEMO_MTP_HBM_FRAC / G9_NEMO_MTP_HBM_EXPS), and sharded moe_latent projections (G9_NEMO_SHARD_LAT=1)
//      budget & residency planner.
//   3. Two-Zone Mixed-Quant HBM2 Hot-Expert Tier (G9_NEMO_HQ_HBM=<overlay.gguf>, G9_NEMO_HQ_PCT, G9_NEMO_HQ_EXPS):
//      - Zone 0 (Pinned HQ Hot Zone): Q5_K / Q6_K / Q8_0 in 64-lane coalesced superblock layout (never evicted)
//      - Zone 1 (Dynamic MXFP4 Warm Zone): compact MXFP4 in HBM2 (swaps dynamically with GTT)
//      - Zone 2 (Cold MXFP4 GTT Zone): compact MXFP4 in mapped pinned host RAM
//   4. Host-side superblock repacking slices (Q5_K, Q6_K, Q8_0) + bit-exact ggml-compatible CPU reference
//      for NemoChonk expert `up -> clamped ReLU^2 -> down` arithmetic & self-test.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <string>
#include <vector>

namespace g9 {

#ifdef __HIPCC__
#define NEMO_HQ_HD __host__ __device__
#else
#define NEMO_HQ_HD
#endif

// ---- Quant type tags for per-expert mixed-quant dispatch ----
enum NemoExpQuant : uint8_t {
    NEMO_EXP_QT_MXFP4 = 0,
    NEMO_EXP_QT_Q5_K  = 1,
    NEMO_EXP_QT_Q6_K  = 2,
    NEMO_EXP_QT_Q8_0  = 3,
};

NEMO_HQ_HD inline constexpr uint8_t nemo_pack_exp_qtag(NemoExpQuant up_qt, NemoExpQuant dn_qt) {
    return (uint8_t) (((uint8_t) dn_qt << 4) | ((uint8_t) up_qt & 0x0Fu));
}
NEMO_HQ_HD inline constexpr NemoExpQuant nemo_exp_qtag_up(uint8_t tag) {
    return (NemoExpQuant) (tag & 0x0Fu);
}
NEMO_HQ_HD inline constexpr NemoExpQuant nemo_exp_qtag_dn(uint8_t tag) {
    return (NemoExpQuant) ((tag >> 4) & 0x0Fu);
}

inline const char * nemo_exp_quant_name(NemoExpQuant qt) {
    switch (qt) {
        case NEMO_EXP_QT_MXFP4: return "MXFP4";
        case NEMO_EXP_QT_Q5_K:  return "Q5_K";
        case NEMO_EXP_QT_Q6_K:  return "Q6_K";
        case NEMO_EXP_QT_Q8_0:  return "Q8_0";
    }
    return "unknown";
}

// ---- Superblock & matrix byte sizes for 64-lane coalesced NemoChonk expert layouts ----
// All superblock sizes are exact multiples of 256 bytes and use 100% coalesced 16B/8B/4B lane-major loads:
//   MXFP4 : 128 weights/sb (4 x 32-weight blocks), 17 dwords/lane = 4,352 B/sb
//   Q5_K  : 256 weights/sb (1 x block_q5_K),       44 dwords/lane = 11,264 B/sb (0% padding, 11 x uint4)
//   Q6_K  : 256 weights/sb (1 x block_q6_K + 2B),  53 dwords/lane = 13,568 B/sb (0.95% pad, 13 x uint4 + 1 x u32)
//   Q8_0  : 128 weights/sb (4 x block_q8_0),       34 dwords/lane = 8,704 B/sb  (0% padding, 8 x uint4 + 1 x uint2)
constexpr size_t NEMO_MX4_SB_BYTES  = 17u * 256u;   //  4,352 B / 64x128
constexpr size_t NEMO_Q5K_SB_BYTES  = 44u * 256u;   // 11,264 B / 64x256
constexpr size_t NEMO_Q6K_SB_BYTES  = 53u * 256u;   // 13,568 B / 64x256
constexpr size_t NEMO_Q8_0_SB_BYTES = 34u * 256u;   //  8,704 B / 64x128

// Raw ggml block sizes (bytes and weights per block)
constexpr size_t NEMO_RAW_MXFP4_BLCK = 32u,  NEMO_RAW_MXFP4_BYTES = 17u;
constexpr size_t NEMO_RAW_Q5K_BLCK   = 256u, NEMO_RAW_Q5K_BYTES   = 176u;
constexpr size_t NEMO_RAW_Q6K_BLCK   = 256u, NEMO_RAW_Q6K_BYTES   = 210u;
constexpr size_t NEMO_RAW_Q8_0_BLCK  = 32u,  NEMO_RAW_Q8_0_BYTES  = 34u;

NEMO_HQ_HD inline constexpr int nemo_exp_sb_k(NemoExpQuant qt) {
    return (qt == NEMO_EXP_QT_Q5_K || qt == NEMO_EXP_QT_Q6_K) ? 256 : 128;
}

NEMO_HQ_HD inline constexpr size_t nemo_exp_sb_bytes(NemoExpQuant qt) {
    switch (qt) {
        case NEMO_EXP_QT_MXFP4: return NEMO_MX4_SB_BYTES;
        case NEMO_EXP_QT_Q5_K:  return NEMO_Q5K_SB_BYTES;
        case NEMO_EXP_QT_Q6_K:  return NEMO_Q6K_SB_BYTES;
        case NEMO_EXP_QT_Q8_0:  return NEMO_Q8_0_SB_BYTES;
    }
    return 0u;
}

NEMO_HQ_HD inline constexpr size_t nemo_exp_rg_bytes(NemoExpQuant qt, int K) {
    const int sbk = nemo_exp_sb_k(qt);
    return (size_t) (K / sbk) * nemo_exp_sb_bytes(qt);
}

NEMO_HQ_HD inline constexpr size_t nemo_exp_mat_bytes(NemoExpQuant qt, int K, int N) {
    return (size_t) (N / 64) * nemo_exp_rg_bytes(qt, K);
}

NEMO_HQ_HD inline constexpr size_t nemo_exp_slab_bytes(NemoExpQuant up_qt, NemoExpQuant dn_qt, int moe_latent, int ff_loc) {
    return nemo_exp_mat_bytes(up_qt, moe_latent, ff_loc) + nemo_exp_mat_bytes(dn_qt, ff_loc, moe_latent);
}

// ---- Environment configuration for Wave 25 Track F ----

constexpr size_t NEMO_EXP_MARGIN_STD   = (size_t) 640 << 20;
constexpr size_t NEMO_EXP_MARGIN_SLIM  = (size_t) 384 << 20;
constexpr size_t NEMO_EXP_MARGIN_TIGHT = (size_t) 256 << 20;   // measured MI25 safe floor above 248 MiB peak prefill Gemm
constexpr size_t NEMO_EXP_MARGIN_1SLOT = (size_t) 256 << 20;   // tight + G9_GEMM_1SLOT=1 (matches live 248 MiB MI25 prefill peak)
constexpr size_t NEMO_EXP_MARGIN_FLOOR = (size_t) 96 << 20;
constexpr int    NEMO_TIGHT_DEFAULT_UB = 128;
constexpr int    NEMO_TIGHT_MTP_EXPS   = 64;
constexpr int    NEMO_TIGHT_STAGE_CAP  = 4;
constexpr int    NEMO_TIGHT_SWAP_CAP   = 2;
constexpr int    NEMO_TIGHT_VMAX_DEF   = 8;

struct NemoReclaimCfg {
    int  router_bf16_mode = 1;     // G9_NEMO_ROUTER_BF16: 0=off(FP32), 1=exact BF16(default), 2=force RNE BF16
    int  pf_slim_level = 0;        // G9_NEMO_PF_SLIM: 0=off, 1=slim(384 MiB), 2=tight(160 MiB + ub<=256 + release_scratch)
    bool vram_tight = false;       // G9_VRAM_TIGHT=1 (upgrades PF_SLIM=1 -> tight)
    bool gemm_1slot = false;       // G9_GEMM_1SLOT=1
    int  exp_margin_mb_override = -1; // G9_NEMO_EXP_MARGIN_MB (optional explicit margin in MiB, >= 96)
    int  shard_lat_mode = 0;       // G9_NEMO_SHARD_LAT: 0=off, 1=both lat_down+lat_up, 2=lat_up only (auto=1 in tight mode)
    double mtp_hbm_frac = -1.0;    // G9_NEMO_MTP_HBM_FRAC in [0.0, 1.0], <0 = unset
    int  mtp_hbm_exps = -1;        // G9_NEMO_MTP_HBM_EXPS in [0, n_expert], <0 = unset
    bool mtp_gtt = false;          // G9_NEMO_MTP_GTT=1
    bool mtp_hbm = true;           // G9_NEMO_MTP_HBM (default 1 on gfx900)

    bool pf_slim() const { return pf_slim_level >= 1; }
    bool pf_slim_tight() const { return pf_slim_level >= 2 || (pf_slim_level >= 1 && vram_tight); }
    bool shard_lat_down() const { return shard_lat_mode == 1; }
    bool shard_lat_up() const { return shard_lat_mode == 1 || shard_lat_mode == 2; }

    size_t exp_margin_bytes() const {
        if (exp_margin_mb_override >= 0) {
            return std::max(NEMO_EXP_MARGIN_FLOOR, (size_t) exp_margin_mb_override << 20);
        }
        if (pf_slim_tight()) return gemm_1slot ? NEMO_EXP_MARGIN_1SLOT : NEMO_EXP_MARGIN_TIGHT;
        if (pf_slim()) return NEMO_EXP_MARGIN_SLIM;
        return NEMO_EXP_MARGIN_STD;
    }

    // Resolve MTP blk.40 HBM2 expert cap (-1 = uniform with trunk; 0 = all GTT; >0 = capped at returned count)
    int resolve_mtp_hbm_cap(int n_expert, int n_expert_used) const {
        if (mtp_gtt) return 0;
        if (mtp_hbm_exps >= 0) return std::max(0, std::min(n_expert, mtp_hbm_exps));
        if (mtp_hbm_frac >= 0.0) {
            if (mtp_hbm_frac <= 0.0) return 0;
            const int cnt = (int) std::floor((double) n_expert * std::min(1.0, mtp_hbm_frac) + 1e-6);
            return std::max(std::min(n_expert_used, n_expert), std::min(n_expert, cnt));
        }
        // Auto-cap blk.40 to 64 hottest experts in tight slim mode when HBM2-only MTP drafting is enabled
        if (pf_slim_tight() && mtp_hbm) {
            return std::min(n_expert, std::max(n_expert_used, NEMO_TIGHT_MTP_EXPS));
        }
        return -1;
    }
};

inline NemoReclaimCfg nemo_reclaim_cfg_from(const std::function<const char * (const char *)> & get, bool gfx900_def = true) {
    NemoReclaimCfg c;
    auto env = [&](const char * name) -> const char * {
        if (!get) return nullptr;
        const char * e = get(name);
        return (e && *e) ? e : nullptr;
    };
    if (const char * e = env("G9_NEMO_ROUTER_BF16")) c.router_bf16_mode = std::max(0, std::min(2, atoi(e)));
    if (const char * e = env("G9_VRAM_TIGHT"))       c.vram_tight = atoi(e) != 0;
    if (const char * e = env("G9_GEMM_1SLOT"))       c.gemm_1slot = atoi(e) != 0;
    if (const char * e = env("G9_NEMO_PF_SLIM"))     c.pf_slim_level = std::max(0, atoi(e));
    else if (c.vram_tight)                           c.pf_slim_level = 2;
    if (const char * e = env("G9_NEMO_EXP_MARGIN_MB")) c.exp_margin_mb_override = atoi(e);

    if (const char * e = env("G9_NEMO_SHARD_LAT")) {
        if (std::strcmp(e, "up") == 0 || std::strcmp(e, "UP") == 0) c.shard_lat_mode = 2;
        else c.shard_lat_mode = std::max(0, std::min(2, atoi(e)));
    } else if (c.pf_slim_tight()) {
        c.shard_lat_mode = 1;
    }

    if (const char * e = env("G9_NEMO_MTP_GTT")) c.mtp_gtt = atoi(e) != 0;
    if (const char * e = env("G9_NEMO_MTP_HBM")) c.mtp_hbm = atoi(e) != 0;
    else c.mtp_hbm = gfx900_def;
    if (const char * e = env("G9_NEMO_MTP_HBM_FRAC")) {
        const double v = atof(e);
        if (v > 1.0) c.mtp_hbm_exps = (int) std::floor(v + 0.5);   // convenience: G9_NEMO_MTP_HBM_FRAC=64 -> 64 experts
        else if (v >= 0.0) c.mtp_hbm_frac = v;
    }
    if (const char * e = env("G9_NEMO_MTP_HBM_EXPS")) c.mtp_hbm_exps = std::max(0, atoi(e));
    return c;
}

struct NemoHqTierCfg {
    std::string overlay_path;   // G9_NEMO_HQ_HBM=<overlay.gguf>
    double hq_pct = -1.0;       // G9_NEMO_HQ_PCT in [0, 100]; <0 = auto (~25% of experts capped at 55% HBM2 share)
    int    hq_exps = -1;        // G9_NEMO_HQ_EXPS: explicit per-layer HQ expert count; <0 = unset
    bool   enabled() const { return !overlay_path.empty(); }
};

inline NemoHqTierCfg nemo_hq_tier_cfg_from(const std::function<const char * (const char *)> & get) {
    NemoHqTierCfg c;
    auto env = [&](const char * name) -> const char * {
        if (!get) return nullptr;
        const char * e = get(name);
        return (e && *e) ? e : nullptr;
    };
    if (const char * e = env("G9_NEMO_HQ_HBM")) c.overlay_path = e;
    if (const char * e = env("G9_NEMO_HQ_PCT")) {
        if (std::strcmp(e, "auto") != 0 && std::strcmp(e, "AUTO") != 0) {
            c.hq_pct = std::max(0.0, std::min(100.0, atof(e)));
        }
    }
    if (const char * e = env("G9_NEMO_HQ_EXPS")) c.hq_exps = std::max(0, atoi(e));
    return c;
}

// ---- Exact IEEE-754 f16 / bf16 host helpers ----
inline uint32_t nemo_f2u(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}
inline float nemo_u2f(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float nemo_bf16_to_f32(uint16_t b) {
    return nemo_u2f((uint32_t) b << 16);
}

inline uint16_t nemo_f32_to_bf16_rne(float f) {
    const uint32_t u = nemo_f2u(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((u >> 16) | 0x0040u);   // NaN -> quiet NaN
    const uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) ((u + round_bias) >> 16);
}

inline float nemo_f16_to_f32(uint16_t h) {
    const uint32_t sg = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 31u;
    const uint32_t m = h & 0x3FFu;
    if (e == 0) return nemo_u2f(sg | nemo_f2u((float) m * (1.0f / 16777216.0f)));
    return nemo_u2f(sg | (e == 31u ? 0x7F800000u : (e + 112u) << 23) | (m << 13));
}

inline uint16_t nemo_f32_to_f16(float f) {
    const uint32_t u = nemo_f2u(f);
    const uint32_t sg = (u >> 16) & 0x8000u;
    const uint32_t a = u & 0x7FFFFFFFu;
    if (a >= 0x7F800000u) return (uint16_t) (sg | (a > 0x7F800000u ? 0x7E00u : 0x7C00u));
    if (a >= 0x477FF000u) return (uint16_t) (sg | 0x7C00u);
    if (a < 0x38800000u) return (uint16_t) (sg | (uint32_t) std::rintf(nemo_u2f(a) * 16777216.0f));
    const uint32_t m = a - 0x38000000u;
    return (uint16_t) (sg | ((m + 0x0FFFu + ((m >> 13) & 1u)) >> 13));
}

inline float nemo_e8m0_to_f32(uint8_t x) {
    const uint32_t bits = (uint32_t) x << 23;
    return nemo_u2f(bits > 0x00400000u ? bits : 0x00400000u);
}

// Check whether every element of an FP32 router matrix is losslessly representable as BF16 (lower 16 bits == 0).
inline bool nemo_f32_is_exact_bf16(const float * src, size_t n) {
    if (!src) return false;
    uint32_t lo = 0u;
    for (size_t i = 0; i < n; ++i) {
        lo |= nemo_f2u(src[i]) & 0xFFFFu;
        if (lo) return false;
    }
    return true;
}

// Pack FP32 router weights into compact BF16 (returns false without packing if !allow_lossy and any element is non-exact).
inline bool nemo_pack_router_bf16(const float * src, uint16_t * dst, size_t n, bool allow_lossy) {
    if (!src || !dst) return false;
    if (!allow_lossy && !nemo_f32_is_exact_bf16(src, n)) return false;
    if (!allow_lossy) {
        for (size_t i = 0; i < n; ++i) dst[i] = (uint16_t) (nemo_f2u(src[i]) >> 16);
    } else {
        for (size_t i = 0; i < n; ++i) dst[i] = nemo_f32_to_bf16_rne(src[i]);
    }
    return true;
}

// Exact CPU reference for k_nemo_router_bf16 (row-major BF16 W[N][K] . x[K] -> y[N] in FP32, matching wave64 reduction).
inline void nemo_router_bf16_ref(const uint16_t * W, const float * x, float * y, int K, int N) {
    for (int r = 0; r < N; ++r) {
        const uint16_t * wr = W + (size_t) r * K;
        float lane_acc[64] = {};
        const int n8 = K / 8;
        for (int c = 0; c < n8; ++c) {
            const int l = c & 63;
            const int base = c * 8;
            float a = lane_acc[l];
            a = std::fmaf(nemo_bf16_to_f32(wr[base + 0]), x[base + 0], a);
            a = std::fmaf(nemo_bf16_to_f32(wr[base + 1]), x[base + 1], a);
            a = std::fmaf(nemo_bf16_to_f32(wr[base + 2]), x[base + 2], a);
            a = std::fmaf(nemo_bf16_to_f32(wr[base + 3]), x[base + 3], a);
            a = std::fmaf(nemo_bf16_to_f32(wr[base + 4]), x[base + 4], a);
            a = std::fmaf(nemo_bf16_to_f32(wr[base + 5]), x[base + 5], a);
            a = std::fmaf(nemo_bf16_to_f32(wr[base + 6]), x[base + 6], a);
            a = std::fmaf(nemo_bf16_to_f32(wr[base + 7]), x[base + 7], a);
            lane_acc[l] = a;
        }
        for (int k = n8 * 8; k < K; ++k) {
            lane_acc[k & 63] = std::fmaf(nemo_bf16_to_f32(wr[k]), x[k], lane_acc[k & 63]);
        }
        // Match wave_sum64 butterfly reduction (o = 32, 16, 8, 4, 2, 1)
        for (int o = 32; o > 0; o >>= 1) {
            for (int l = 0; l < o; ++l) lane_acc[l] += lane_acc[l + o];
        }
        y[r] = lane_acc[0];
    }
}

// ---- HBM2 Budget & Residency Reclaim Planner (1M ctx 55.3% -> 60%+ modeling) ----

struct NemoResidencyPlanIn {
    int n_cards = 2;
    int n_trunk_moe = 28;        // NemoChonk-Nano-95B trunk MoE layers
    bool has_mtp = true;         // blk.40 MTP layer loaded
    int n_expert = 512;
    int n_expert_used = 10;
    int n_embd = 3072;
    int moe_latent = 768;
    int ff_full = 4096;
    size_t lat_proj_bytes_per_mat = 4718592u; // 3072*768*2 (BF16/F16) or 2,506,752 (Q8_0) per matrix
    int base_ubatch = 512;
    int base_trunk_hbm = 283;    // measured Wave 23 1M ctx baseline (55.3% @ PF_SLIM=1, U=512, uniform MTP)
    int base_stage_slots = 16;
    int base_swap_slots = 16;
    NemoReclaimCfg cfg{};
};

struct NemoResidencyPlanOut {
    size_t slab_bytes = 0;
    size_t saved_router_bf16 = 0;
    size_t saved_margin = 0;
    size_t saved_pf_scratch = 0;
    size_t saved_staging = 0;
    size_t saved_verify_tight = 0;
    size_t saved_shard_lat = 0;
    size_t saved_non_expert_total = 0;
    size_t saved_mtp_rebalance = 0;
    int effective_ubatch = 512;
    int mtp_hbm_experts = 0;
    int trunk_hbm_experts = 0;
    double trunk_residency_pct() const { return 100.0 * (double) trunk_hbm_experts / 512.0; }
};

inline size_t nemo_pf_scratch_bytes_est(int n_cards, int U, int VX, bool pf_f16, bool tight) {
    constexpr int D = 3072, LAT = 768, KU = 10, NE = 512, FF_FULL = 4096;
    const int ff_loc = FF_FULL / n_cards;
    const int U_f32 = pf_f16 ? VX : U;
    const size_t align256 = 256u;
    auto a256 = [&](size_t x) { return (x + align256 - 1u) & ~(align256 - 1u); };
    // Persistent buffers: pf_streams (always U), pf_cur (U), pf_emb/pf_shortcut/pf_tmp (aliased/shrunk in tight f16)
    const size_t pf_emb = (tight && pf_f16) ? 0u : (size_t) U * D * 4u;
    const size_t pf_streams = (size_t) U * 3u * D * 4u;
    const size_t pf_cur = (size_t) U * D * 4u;
    const size_t pf_sc = (tight && pf_f16) ? (size_t) U_f32 * D * 4u : (size_t) U * D * 4u;
    const size_t pf_tmp = (tight && pf_f16) ? (size_t) std::max(U_f32, 16) * D * 4u : (size_t) U * D * 4u;
    const size_t pf_meta = (size_t) U * KU * 8u + (size_t) (U * KU + NE) * 72u;
    const size_t pf_h_pers = pf_f16 ? (size_t) U * 3u * D * 2u : 0u;
    // Phase arena (dominated by MoE phase at U >= 64)
    const size_t moe_h = pf_f16 ? std::max((size_t) U * KU * ff_loc * 2u, (size_t) VX * KU * ff_loc * 4u)
                                : (size_t) U * KU * ff_loc * 4u;
    const size_t moe_part = (size_t) U * KU * LAT * 4u;
    const size_t moe_misc = (size_t) U * (ff_loc * 2u + LAT * 4u + (pf_f16 ? (NE * 2u + LAT * 6u + 2u * D * 2u) : (NE * 4u + LAT * 8u + 2u * D * 4u)));
    const size_t arena = a256(moe_h) + a256(moe_part) + a256(moe_misc);
    return pf_emb + pf_streams + pf_cur + pf_sc + pf_tmp + pf_meta + pf_h_pers + arena;
}

inline NemoResidencyPlanOut nemo_plan_hbm2_residency(const NemoResidencyPlanIn & in) {
    NemoResidencyPlanOut out{};
    const int ff_loc = in.ff_full / in.n_cards;
    out.slab_bytes = nemo_exp_slab_bytes(NEMO_EXP_QT_MXFP4, NEMO_EXP_QT_MXFP4, in.moe_latent, ff_loc);
    const int n_moe_all = in.n_trunk_moe + (in.has_mtp ? 1 : 0);

    // 1. Direct BF16 router savings (3.00 MiB/layer for 3072 x 512)
    if (in.cfg.router_bf16_mode >= 1) {
        out.saved_router_bf16 = (size_t) n_moe_all * (size_t) in.n_embd * (size_t) in.n_expert * 2u;
    }

    // 2. Margin reclaim relative to PF_SLIM=1 baseline (384 MiB)
    const size_t cur_margin = in.cfg.exp_margin_bytes();
    if (cur_margin < NEMO_EXP_MARGIN_SLIM) {
        out.saved_margin = NEMO_EXP_MARGIN_SLIM - cur_margin;
    }

    // 3. Tight slim prefill ubatch cap (512 -> 128) & persistent buffer shrink
    out.effective_ubatch = in.cfg.pf_slim_tight() ? std::min(in.base_ubatch, NEMO_TIGHT_DEFAULT_UB) : in.base_ubatch;
    const int eff_vx = in.cfg.pf_slim_tight() ? NEMO_TIGHT_VMAX_DEF : 16;
    const size_t base_pf = nemo_pf_scratch_bytes_est(in.n_cards, in.base_ubatch, 16, true, false);
    const size_t new_pf  = nemo_pf_scratch_bytes_est(in.n_cards, out.effective_ubatch, eff_vx, true, in.cfg.pf_slim_tight());
    if (new_pf < base_pf) out.saved_pf_scratch = base_pf - new_pf;

    // 4. Tight staging pool caps (16->4 verify/pf stage slots, 16->2 async swap slots) + tight auto vmax (16->8)
    if (in.cfg.pf_slim_tight()) {
        const int new_stage = std::min(in.base_stage_slots, NEMO_TIGHT_STAGE_CAP);
        const int new_swap  = std::min(in.base_swap_slots, NEMO_TIGHT_SWAP_CAP);
        out.saved_staging = (size_t) ((in.base_stage_slots - new_stage) + (in.base_swap_slots - new_swap)) * out.slab_bytes;
        // verify_n auto vmax 16->8: v_hist (32*8*8448*4) + v_logits (8*65536*4) + v_alpha/v_beta + v_q8 (~12.3 MiB/card on 2 cards)
        const size_t n_gdp = 32u, conv_loc = 16896u / (size_t) in.n_cards, v_loc = 131072u / (size_t) in.n_cards;
        const size_t gh_loc = 24u / (size_t) in.n_cards;
        out.saved_verify_tight = 8u * (n_gdp * (conv_loc + 4u * gh_loc) * 4u + v_loc * 4u);
    }

    // 5. Sharded moe_latent projections (ffn_latent_down + ffn_latent_up) across n_cards
    if (in.n_cards > 1 && in.cfg.shard_lat_mode > 0) {
        const int n_sharded = (in.cfg.shard_lat_down() ? 1 : 0) + (in.cfg.shard_lat_up() ? 1 : 0);
        const size_t saved_per_mat = in.lat_proj_bytes_per_mat - (in.lat_proj_bytes_per_mat / (size_t) in.n_cards);
        out.saved_shard_lat = (size_t) n_moe_all * (size_t) n_sharded * saved_per_mat;
    }

    out.saved_non_expert_total = out.saved_router_bf16 + out.saved_margin + out.saved_pf_scratch +
                                 out.saved_staging + out.saved_verify_tight + out.saved_shard_lat;

    // Total HBM2 expert pool starting from baseline
    const size_t base_pool = (size_t) n_moe_all * (size_t) in.base_trunk_hbm * out.slab_bytes;
    const size_t new_pool  = base_pool + out.saved_non_expert_total;

    const int mtp_cap = in.has_mtp ? in.cfg.resolve_mtp_hbm_cap(in.n_expert, in.n_expert_used) : 0;
    if (!in.has_mtp || mtp_cap == 0) {
        out.mtp_hbm_experts = 0;
        out.trunk_hbm_experts = (int) std::min<size_t>((size_t) in.n_expert, new_pool / ((size_t) in.n_trunk_moe * out.slab_bytes));
        if (in.has_mtp) out.saved_mtp_rebalance = (size_t) in.base_trunk_hbm * out.slab_bytes;
    } else if (mtp_cap > 0) {
        out.mtp_hbm_experts = std::min(in.n_expert, mtp_cap);
        const size_t mtp_b = (size_t) out.mtp_hbm_experts * out.slab_bytes;
        const size_t trunk_b = new_pool > mtp_b ? (new_pool - mtp_b) : 0u;
        out.trunk_hbm_experts = (int) std::min<size_t>((size_t) in.n_expert, trunk_b / ((size_t) in.n_trunk_moe * out.slab_bytes));
        if (in.base_trunk_hbm > out.mtp_hbm_experts) {
            out.saved_mtp_rebalance = (size_t) (in.base_trunk_hbm - out.mtp_hbm_experts) * out.slab_bytes;
        }
    } else {
        const int uniform = (int) std::min<size_t>((size_t) in.n_expert, new_pool / ((size_t) n_moe_all * out.slab_bytes));
        out.trunk_hbm_experts = uniform;
        out.mtp_hbm_experts = uniform;
    }
    return out;
}

// ---- Two-Zone Mixed-Quant HBM2 Planner ([Zone 0: Pinned HQ] + [Zone 1: Dynamic MXFP4] + [Zone 2: Cold GTT MXFP4]) ----

struct NemoHqLayerPlan {
    NemoExpQuant up_qt = NEMO_EXP_QT_MXFP4;
    NemoExpQuant dn_qt = NEMO_EXP_QT_MXFP4;
    size_t hq_up_bytes = 0;
    size_t hq_dn_bytes = 0;
    size_t hq_slab_bytes = 0;     // 0 if layer has no HQ overlay
    size_t mx4_slab_bytes = 0;
    int n_hq = 0;                 // Zone 0: pinned HQ experts in HBM2 (never evicted)
    int n_mx4_hbm = 0;            // Zone 1: dynamic MXFP4 experts in HBM2 (swappable with GTT)
    int n_gtt = 0;                // Zone 2: cold MXFP4 experts in pinned GTT
    int gtt_cap = 0;              // n_gtt + (1 spare slot if n_mx4_hbm > 0 && n_gtt > 0)
    size_t hq_offset_bytes = 0;   // byte offset inside contiguous hbm_pool Zone 0
    size_t mx4_offset_bytes = 0;  // byte offset inside contiguous hbm_pool Zone 1 (relative to hbm_pool)
    size_t gtt_slot_off = 0;      // slot offset inside gtt_host / gtt_dev
};

struct NemoHqPoolPlan {
    std::vector<NemoHqLayerPlan> layers;
    size_t total_hq_bytes = 0;    // Zone 0 total HBM2 bytes
    size_t total_mx4_bytes = 0;   // Zone 1 total HBM2 bytes
    size_t total_hbm_bytes = 0;   // Zone 0 + Zone 1 (guaranteed <= hbm_budget)
    size_t total_gtt_slabs = 0;   // Zone 2 total MXFP4 GTT slots (including swap spares)
    size_t total_gtt_bytes = 0;
    int total_hq_experts = 0;
    int total_mx4_hbm_experts = 0;
    int total_gtt_experts = 0;
    bool active() const { return total_hq_experts > 0; }
};

// Plan per-layer Zone 0 (Pinned HQ), Zone 1 (Dynamic MXFP4 HBM2), and Zone 2 (Cold GTT MXFP4)
// within `hbm_budget` bytes, respecting optional `mtp_hbm_cap` for the trailing MTP layer (`mtp_layer_idx`).
// Guarantees: total_hbm_bytes <= hbm_budget, every offset 256-byte aligned, n_hq + n_mx4_hbm + n_gtt == n_expert.
inline NemoHqPoolPlan nemo_plan_hq_two_zone(
    int n_moe, int n_expert, int moe_latent, int ff_loc,
    const std::vector<NemoExpQuant> & up_qts,
    const std::vector<NemoExpQuant> & dn_qts,
    size_t hbm_budget,
    const NemoHqTierCfg & hq_cfg,
    int mtp_layer_idx = -1,
    int mtp_hbm_cap = -1) {
    NemoHqPoolPlan plan;
    if (n_moe <= 0 || n_expert <= 0) return plan;
    const size_t mx4_slab = nemo_exp_slab_bytes(NEMO_EXP_QT_MXFP4, NEMO_EXP_QT_MXFP4, moe_latent, ff_loc);
    plan.layers.resize((size_t) n_moe);

    // 1. Initialize per-layer slab sizes
    for (int m = 0; m < n_moe; ++m) {
        NemoHqLayerPlan & lp = plan.layers[(size_t) m];
        lp.up_qt = (m < (int) up_qts.size()) ? up_qts[(size_t) m] : NEMO_EXP_QT_MXFP4;
        lp.dn_qt = (m < (int) dn_qts.size()) ? dn_qts[(size_t) m] : NEMO_EXP_QT_MXFP4;
        lp.mx4_slab_bytes = mx4_slab;
        if (lp.up_qt != NEMO_EXP_QT_MXFP4 || lp.dn_qt != NEMO_EXP_QT_MXFP4) {
            lp.hq_up_bytes = nemo_exp_mat_bytes(lp.up_qt, moe_latent, ff_loc);
            lp.hq_dn_bytes = nemo_exp_mat_bytes(lp.dn_qt, ff_loc, moe_latent);
            lp.hq_slab_bytes = lp.hq_up_bytes + lp.hq_dn_bytes;
        }
    }

    // 2. Reserve MTP layer's HBM2 budget first when mtp_hbm_cap >= 0 (keep MTP in compact MXFP4 unless HQ overlay present & desired)
    size_t rem_budget = hbm_budget;
    int n_trunk = n_moe;
    if (mtp_layer_idx >= 0 && mtp_layer_idx < n_moe && mtp_hbm_cap >= 0) {
        NemoHqLayerPlan & ml = plan.layers[(size_t) mtp_layer_idx];
        const int want = std::max(0, std::min(n_expert, mtp_hbm_cap));
        const int fit  = mx4_slab > 0 ? (int) std::min<size_t>((size_t) want, rem_budget / mx4_slab) : 0;
        ml.n_hq = 0;
        ml.n_mx4_hbm = fit;
        rem_budget -= (size_t) fit * mx4_slab;
        n_trunk = n_moe - 1;
    }

    // 3. Allocate Zone 0 (Pinned HQ) across layers that have an HQ overlay
    std::vector<int> hq_layers;
    for (int m = 0; m < n_moe; ++m) {
        if (m == mtp_layer_idx && mtp_hbm_cap >= 0) continue;
        if (plan.layers[(size_t) m].hq_slab_bytes > 0) hq_layers.push_back(m);
    }

    if (!hq_layers.empty() && rem_budget > 0) {
        size_t one_hq_all = 0;
        for (int m : hq_layers) one_hq_all += plan.layers[(size_t) m].hq_slab_bytes;

        int target_hq = 0;
        if (hq_cfg.hq_exps >= 0) {
            target_hq = std::min(n_expert, hq_cfg.hq_exps);
        } else if (hq_cfg.hq_pct >= 0.0) {
            target_hq = std::min(n_expert, (int) std::floor((double) n_expert * (hq_cfg.hq_pct / 100.0) + 1e-6));
        } else {
            // Auto: if full HQ fits in rem_budget, use 100% HQ; else target top 25% capped at 55% of rem_budget
            if ((size_t) n_expert * one_hq_all <= rem_budget) {
                target_hq = n_expert;
            } else {
                const int cap_25 = std::max(1, n_expert / 4);
                const int cap_55 = one_hq_all > 0 ? (int) ((size_t) ((double) rem_budget * 0.55) / one_hq_all) : 0;
                target_hq = std::min(cap_25, std::max(1, cap_55));
            }
        }
        const int max_fit_hq = one_hq_all > 0 ? (int) std::min<size_t>((size_t) n_expert, rem_budget / one_hq_all) : 0;
        const int actual_hq = std::max(0, std::min(target_hq, max_fit_hq));
        for (int m : hq_layers) {
            plan.layers[(size_t) m].n_hq = actual_hq;
            rem_budget -= (size_t) actual_hq * plan.layers[(size_t) m].hq_slab_bytes;
        }
    }

    // 4. Fill remaining HBM2 budget with Zone 1 (Dynamic MXFP4 Warm Zone) across non-capped layers
    std::vector<int> warm_layers;
    for (int m = 0; m < n_moe; ++m) {
        if (m == mtp_layer_idx && mtp_hbm_cap >= 0) continue;
        if (plan.layers[(size_t) m].n_hq < n_expert) warm_layers.push_back(m);
    }
    if (!warm_layers.empty() && mx4_slab > 0 && rem_budget >= mx4_slab) {
        // Round-robin fill evenly across layers up to n_expert - n_hq
        bool progress = true;
        while (progress && rem_budget >= mx4_slab) {
            progress = false;
            for (int m : warm_layers) {
                NemoHqLayerPlan & lp = plan.layers[(size_t) m];
                if (lp.n_hq + lp.n_mx4_hbm < n_expert && rem_budget >= mx4_slab) {
                    ++lp.n_mx4_hbm;
                    rem_budget -= mx4_slab;
                    progress = true;
                }
            }
        }
    }
    (void) n_trunk;

    // 5. Compute contiguous 256-byte-aligned Zone 0 -> Zone 1 offsets and Zone 2 GTT slots
    size_t hq_cursor = 0;
    for (int m = 0; m < n_moe; ++m) {
        NemoHqLayerPlan & lp = plan.layers[(size_t) m];
        lp.hq_offset_bytes = hq_cursor;
        hq_cursor += (size_t) lp.n_hq * lp.hq_slab_bytes;
        plan.total_hq_experts += lp.n_hq;
    }
    plan.total_hq_bytes = hq_cursor;

    size_t mx4_cursor = plan.total_hq_bytes;
    size_t gtt_cursor = 0;
    for (int m = 0; m < n_moe; ++m) {
        NemoHqLayerPlan & lp = plan.layers[(size_t) m];
        lp.mx4_offset_bytes = mx4_cursor;
        mx4_cursor += (size_t) lp.n_mx4_hbm * mx4_slab;
        lp.n_gtt = n_expert - lp.n_hq - lp.n_mx4_hbm;
        // Spare GTT slot only needed when dynamic MXFP4 Zone 1 and Cold GTT Zone 2 both exist
        const bool need_spare = (lp.n_mx4_hbm > 0 && lp.n_gtt > 0);
        lp.gtt_cap = lp.n_gtt + (need_spare ? 1 : 0);
        lp.gtt_slot_off = gtt_cursor;
        gtt_cursor += (size_t) lp.gtt_cap;
        plan.total_mx4_hbm_experts += lp.n_mx4_hbm;
        plan.total_gtt_experts += lp.n_gtt;
    }
    plan.total_mx4_bytes = mx4_cursor - plan.total_hq_bytes;
    plan.total_hbm_bytes = mx4_cursor;
    plan.total_gtt_slabs = gtt_cursor;
    plan.total_gtt_bytes = gtt_cursor * mx4_slab;
    return plan;
}

// ---- Host repacking slices into 64-lane coalesced Nemo HQ layouts ----

// Q5_K slice: 256 weights = 176 bytes = 11 x uint4 per lane -> 11,264 B per 64x256 superblock
inline void nemo_repack_q5k_slice(const uint8_t * raw_mat, int full_K, int row0, int k0, int K, int N, uint8_t * dst) {
    const size_t full_rb = (size_t) (full_K / 256) * NEMO_RAW_Q5K_BYTES;
    const size_t k0_b = (size_t) (k0 / 256) * NEMO_RAW_Q5K_BYTES;
    const int nsb = K / 256;
    const int nrg = N / 64;
    const size_t rg_bytes = (size_t) nsb * NEMO_Q5K_SB_BYTES;
    for (int rg = 0; rg < nrg; ++rg) {
        for (int sb = 0; sb < nsb; ++sb) {
            uint8_t * sbp = dst + (size_t) rg * rg_bytes + (size_t) sb * NEMO_Q5K_SB_BYTES;
            for (int lane = 0; lane < 64; ++lane) {
                const uint8_t * blk = raw_mat + (size_t) (row0 + rg * 64 + lane) * full_rb + k0_b + (size_t) sb * NEMO_RAW_Q5K_BYTES;
                // 11 consecutive 16-byte quads: q0=hdr(d,dmin,scales[12]), q1..q2=qh[32], q3..q10=qs[128]
                for (int q = 0; q < 11; ++q) {
                    std::memcpy(sbp + (size_t) q * 1024u + (size_t) lane * 16u, blk + (size_t) q * 16u, 16u);
                }
            }
        }
    }
}

// Q6_K slice: 256 weights = 210 bytes (ql[128], qh[64], scales[16], d[2]) -> 13 x uint4 + 1 x uint32 = 13,568 B/sb
inline void nemo_repack_q6k_slice(const uint8_t * raw_mat, int full_K, int row0, int k0, int K, int N, uint8_t * dst) {
    const size_t full_rb = (size_t) (full_K / 256) * NEMO_RAW_Q6K_BYTES;
    const size_t k0_b = (size_t) (k0 / 256) * NEMO_RAW_Q6K_BYTES;
    const int nsb = K / 256;
    const int nrg = N / 64;
    const size_t rg_bytes = (size_t) nsb * NEMO_Q6K_SB_BYTES;
    for (int rg = 0; rg < nrg; ++rg) {
        for (int sb = 0; sb < nsb; ++sb) {
            uint8_t * sbp = dst + (size_t) rg * rg_bytes + (size_t) sb * NEMO_Q6K_SB_BYTES;
            for (int lane = 0; lane < 64; ++lane) {
                const uint8_t * blk = raw_mat + (size_t) (row0 + rg * 64 + lane) * full_rb + k0_b + (size_t) sb * NEMO_RAW_Q6K_BYTES;
                // q0..q7 = ql[128], q8..q11 = qh[64], q12 = scales[16]
                for (int q = 0; q < 13; ++q) {
                    std::memcpy(sbp + (size_t) q * 1024u + (size_t) lane * 16u, blk + (size_t) q * 16u, 16u);
                }
                uint16_t dh = 0;
                std::memcpy(&dh, blk + 208u, 2u);
                const uint32_t dw = (uint32_t) dh;
                std::memcpy(sbp + 13u * 1024u + (size_t) lane * 4u, &dw, 4u);
            }
        }
    }
}

// Q8_0 slice: 4 blocks = 128 weights = 4 x (d[2], qs[32]) -> 8 x uint4 (qs[128]) + 1 x uint2 (d[4]) = 8,704 B/sb
inline void nemo_repack_q8_0_slice(const uint8_t * raw_mat, int full_K, int row0, int k0, int K, int N, uint8_t * dst) {
    const size_t full_rb = (size_t) (full_K / 32) * NEMO_RAW_Q8_0_BYTES;
    const size_t k0_b = (size_t) (k0 / 32) * NEMO_RAW_Q8_0_BYTES;
    const int nsb = K / 128;
    const int nrg = N / 64;
    const size_t rg_bytes = (size_t) nsb * NEMO_Q8_0_SB_BYTES;
    for (int rg = 0; rg < nrg; ++rg) {
        for (int sb = 0; sb < nsb; ++sb) {
            uint8_t * sbp = dst + (size_t) rg * rg_bytes + (size_t) sb * NEMO_Q8_0_SB_BYTES;
            for (int lane = 0; lane < 64; ++lane) {
                const uint8_t * row = raw_mat + (size_t) (row0 + rg * 64 + lane) * full_rb + k0_b + (size_t) (sb * 4) * NEMO_RAW_Q8_0_BYTES;
                uint16_t ds[4] = {};
                for (int b = 0; b < 4; ++b) {
                    const uint8_t * blk = row + (size_t) b * NEMO_RAW_Q8_0_BYTES;
                    std::memcpy(&ds[b], blk, 2u);
                    std::memcpy(sbp + (size_t) (2 * b + 0) * 1024u + (size_t) lane * 16u, blk + 2u, 16u);
                    std::memcpy(sbp + (size_t) (2 * b + 1) * 1024u + (size_t) lane * 16u, blk + 18u, 16u);
                }
                std::memcpy(sbp + 8u * 1024u + (size_t) lane * 8u, ds, 8u);
            }
        }
    }
}

inline void nemo_repack_hq_slice(NemoExpQuant qt, const uint8_t * raw_mat, int full_K, int row0, int k0, int K, int N, uint8_t * dst) {
    switch (qt) {
        case NEMO_EXP_QT_Q5_K: nemo_repack_q5k_slice(raw_mat, full_K, row0, k0, K, N, dst); break;
        case NEMO_EXP_QT_Q6_K: nemo_repack_q6k_slice(raw_mat, full_K, row0, k0, K, N, dst); break;
        case NEMO_EXP_QT_Q8_0: nemo_repack_q8_0_slice(raw_mat, full_K, row0, k0, K, N, dst); break;
        default: break;
    }
}

// ---- Exact ggml reference dequantizers + NemoChonk packed HQ matvec CPU references (for self-test & unit tests) ----

inline float nemo_clamp_relu_sqr(float x, float clamp_c) {
    if (x <= 0.0f) return 0.0f;
    const float r = clamp_c > 0.0f ? clamp_c * std::tanh(x / clamp_c) : x;
    return r * r;
}

inline void nemo_get_scale_min_k4(int j, const uint8_t * q, uint8_t & sc, uint8_t & m) {
    if (j < 4) {
        sc = (uint8_t) (q[j] & 63u);
        m  = (uint8_t) (q[j + 4] & 63u);
    } else {
        sc = (uint8_t) ((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m  = (uint8_t) ((q[j + 4] >> 4)    | ((q[j]     >> 6) << 4));
    }
}

inline void nemo_dequant_q5k_row_ggml(const uint8_t * raw, int K, float * out) {
    const int nb = K / 256;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * blk = raw + (size_t) i * NEMO_RAW_Q5K_BYTES;
        uint16_t dh = 0, dmh = 0;
        std::memcpy(&dh, blk, 2u);
        std::memcpy(&dmh, blk + 2u, 2u);
        const float d = nemo_f16_to_f32(dh);
        const float dmin = nemo_f16_to_f32(dmh);
        const uint8_t * scales = blk + 4u;
        const uint8_t * qh = blk + 16u;
        const uint8_t * ql = blk + 48u;
        int is = 0;
        uint8_t u1 = 1u, u2 = 2u;
        float * y = out + (size_t) i * 256u;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
            nemo_get_scale_min_k4(is + 0, scales, sc1, m1);
            nemo_get_scale_min_k4(is + 1, scales, sc2, m2);
            const float d1 = d * (float) sc1, min1 = dmin * (float) m1;
            const float d2 = d * (float) sc2, min2 = dmin * (float) m2;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (float) ((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u)) - min1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (float) ((ql[l] >> 4)    + ((qh[l] & u2) ? 16u : 0u)) - min2;
            ql += 32;
            is += 2;
            u1 = (uint8_t) (u1 << 2);
            u2 = (uint8_t) (u2 << 2);
        }
    }
}

inline void nemo_dequant_q6k_row_ggml(const uint8_t * raw, int K, float * out) {
    const int nb = K / 256;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * blk = raw + (size_t) i * NEMO_RAW_Q6K_BYTES;
        const uint8_t * ql = blk;
        const uint8_t * qh = blk + 128u;
        const int8_t  * sc = (const int8_t *) (blk + 192u);
        uint16_t dh = 0;
        std::memcpy(&dh, blk + 208u, 2u);
        const float d = nemo_f16_to_f32(dh);
        float * y = out + (size_t) i * 256u;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = (int) ((ql[l +  0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int q2 = (int) ((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int q3 = (int) ((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int q4 = (int) ((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                y[l +  0] = d * (float) sc[is + 0] * (float) q1;
                y[l + 32] = d * (float) sc[is + 2] * (float) q2;
                y[l + 64] = d * (float) sc[is + 4] * (float) q3;
                y[l + 96] = d * (float) sc[is + 6] * (float) q4;
            }
            y  += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

inline void nemo_dequant_q8_0_row_ggml(const uint8_t * raw, int K, float * out) {
    const int nb = K / 32;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * blk = raw + (size_t) i * NEMO_RAW_Q8_0_BYTES;
        uint16_t dh = 0;
        std::memcpy(&dh, blk, 2u);
        const float d = nemo_f16_to_f32(dh);
        const int8_t * qs = (const int8_t *) (blk + 2u);
        for (int j = 0; j < 32; ++j) out[(size_t) i * 32u + j] = (float) qs[j] * d;
    }
}

// Packed 64-lane HQ matvec CPU reference (mirrors exact device kernel superblock/sub-block schedule!)
inline void nemo_hq_packed_mv_ref(NemoExpQuant qt, const uint8_t * packed, const float * x, float * out, int K, int N, int waves = 4) {
    const int nrg = N / 64;
    const size_t rg_b = nemo_exp_rg_bytes(qt, K);
    const size_t sb_b = nemo_exp_sb_bytes(qt);
    for (int rg = 0; rg < nrg; ++rg) {
        const uint8_t * rg_p = packed + (size_t) rg * rg_b;
        for (int lane = 0; lane < 64; ++lane) {
            float red[8] = {};
            if (qt == NEMO_EXP_QT_Q5_K) {
                const int n_blk = K / 256;
                const int n_sub = n_blk * 8;
                for (int w = 0; w < waves; ++w) {
                    float acc = 0.0f;
                    for (int s = w; s < n_sub; s += waves) {
                        const int blk = s >> 3;
                        const int is = s & 7;
                        const uint8_t * sbp = rg_p + (size_t) blk * sb_b;
                        uint8_t hdr[16];
                        std::memcpy(hdr, sbp + (size_t) lane * 16u, 16u);
                        uint16_t dh = 0, dmh = 0;
                        std::memcpy(&dh, hdr, 2u);
                        std::memcpy(&dmh, hdr + 2u, 2u);
                        uint8_t sc = 0, mn = 0;
                        nemo_get_scale_min_k4(is, hdr + 4u, sc, mn);
                        const float ds = nemo_f16_to_f32(dh) * (float) sc;
                        const float dm = nemo_f16_to_f32(dmh) * (float) mn;
                        const int ql_q0 = 3 + (is >> 1) * 2;
                        const int ql_sh = (is & 1) * 4;
                        const uint8_t qh_bit = (uint8_t) (1u << is);
                        float sq = 0.0f, sx = 0.0f;
                        const float * xs = x + (size_t) blk * 256u + (size_t) is * 32u;
                        for (int half = 0; half < 2; ++half) {
                            uint8_t qlb[16], qhb[16];
                            std::memcpy(qlb, sbp + (size_t) (ql_q0 + half) * 1024u + (size_t) lane * 16u, 16u);
                            std::memcpy(qhb, sbp + (size_t) (1 + half) * 1024u + (size_t) lane * 16u, 16u);
                            for (int j = 0; j < 16; ++j) {
                                const int q5 = ((qlb[j] >> ql_sh) & 0x0Fu) + ((qhb[j] & qh_bit) ? 16 : 0);
                                const float xv = xs[half * 16 + j];
                                sq = std::fmaf((float) q5, xv, sq);
                                sx += xv;
                            }
                        }
                        acc = std::fmaf(ds, sq, std::fmaf(-dm, sx, acc));
                    }
                    red[w] = acc;
                }
            } else if (qt == NEMO_EXP_QT_Q6_K) {
                const int n_blk = K / 256;
                const int n_sub = n_blk * 8;
                for (int w = 0; w < waves; ++w) {
                    float acc = 0.0f;
                    for (int s = w; s < n_sub; s += waves) {
                        const int blk = s >> 3;
                        const int sub = s & 7;
                        const int half128 = sub >> 2;
                        const int qidx = sub & 3;
                        const uint8_t * sbp = rg_p + (size_t) blk * sb_b;
                        uint32_t dw = 0;
                        std::memcpy(&dw, sbp + 13u * 1024u + (size_t) lane * 4u, 4u);
                        const float d = nemo_f16_to_f32((uint16_t) (dw & 0xFFFFu));
                        int8_t scb[16];
                        std::memcpy(scb, sbp + 12u * 1024u + (size_t) lane * 16u, 16u);
                        const int ql_q0 = half128 * 4 + (qidx & 1) * 2;
                        const int qh_q0 = 8 + half128 * 2;
                        const int ql_sh = (qidx >> 1) * 4;
                        const int qh_sh = qidx * 2;
                        const int sc_base = half128 * 8 + qidx * 2;
                        const float * xs = x + (size_t) blk * 256u + (size_t) sub * 32u;
                        for (int h16 = 0; h16 < 2; ++h16) {
                            uint8_t qlb[16], qhb[16];
                            std::memcpy(qlb, sbp + (size_t) (ql_q0 + h16) * 1024u + (size_t) lane * 16u, 16u);
                            std::memcpy(qhb, sbp + (size_t) (qh_q0 + h16) * 1024u + (size_t) lane * 16u, 16u);
                            float sq = 0.0f;
                            for (int j = 0; j < 16; ++j) {
                                const int q6 = (int) (((qlb[j] >> ql_sh) & 0x0Fu) | (((qhb[j] >> qh_sh) & 3u) << 4)) - 32;
                                sq = std::fmaf((float) q6, xs[h16 * 16 + j], sq);
                            }
                            acc = std::fmaf(d * (float) scb[sc_base + h16], sq, acc);
                        }
                    }
                    red[w] = acc;
                }
            } else if (qt == NEMO_EXP_QT_Q8_0) {
                const int nsb = K / 128;
                for (int w = 0; w < waves; ++w) {
                    float acc = 0.0f;
                    if (waves == 4) {
                        for (int sb = 0; sb < nsb; ++sb) {
                            const uint8_t * sbp = rg_p + (size_t) sb * sb_b;
                            uint16_t ds[4];
                            std::memcpy(ds, sbp + 8u * 1024u + (size_t) lane * 8u, 8u);
                            const float d = nemo_f16_to_f32(ds[w]);
                            int8_t qb[32];
                            std::memcpy(qb,      sbp + (size_t) (2 * w + 0) * 1024u + (size_t) lane * 16u, 16u);
                            std::memcpy(qb + 16, sbp + (size_t) (2 * w + 1) * 1024u + (size_t) lane * 16u, 16u);
                            const float * xs = x + (size_t) (sb * 4 + w) * 32u;
                            float sq = 0.0f;
                            for (int j = 0; j < 32; ++j) sq = std::fmaf((float) qb[j], xs[j], sq);
                            acc = std::fmaf(d, sq, acc);
                        }
                    } else {
                        for (int sb = w; sb < nsb; sb += waves) {
                            const uint8_t * sbp = rg_p + (size_t) sb * sb_b;
                            uint16_t ds[4];
                            std::memcpy(ds, sbp + 8u * 1024u + (size_t) lane * 8u, 8u);
                            for (int b = 0; b < 4; ++b) {
                                const float d = nemo_f16_to_f32(ds[b]);
                                int8_t qb[32];
                                std::memcpy(qb,      sbp + (size_t) (2 * b + 0) * 1024u + (size_t) lane * 16u, 16u);
                                std::memcpy(qb + 16, sbp + (size_t) (2 * b + 1) * 1024u + (size_t) lane * 16u, 16u);
                                const float * xs = x + (size_t) (sb * 4 + b) * 32u;
                                float sq = 0.0f;
                                for (int j = 0; j < 32; ++j) sq = std::fmaf((float) qb[j], xs[j], sq);
                                acc = std::fmaf(d, sq, acc);
                            }
                        }
                    }
                    red[w] = acc;
                }
            }
            float s = (red[0] + red[1]) + (red[2] + red[3]);
            if (waves == 8) s += (red[4] + red[5]) + (red[6] + red[7]);
            out[rg * 64 + lane] = s;
        }
    }
}

// End-to-end CPU reference for one NemoChonk HQ expert: y = w_route * (W_dn @ clamp_relu_sqr(W_up @ lat_in))
inline void nemo_hq_expert_eval_packed(
    NemoExpQuant up_qt, NemoExpQuant dn_qt,
    const uint8_t * packed_up, const uint8_t * packed_dn,
    const float * lat_in, float w_route, float clamp_c,
    int moe_latent, int ff_loc, float * out_lat) {
    std::vector<float> h((size_t) ff_loc, 0.0f);
    nemo_hq_packed_mv_ref(up_qt, packed_up, lat_in, h.data(), moe_latent, ff_loc, 4);
    for (int i = 0; i < ff_loc; ++i) h[(size_t) i] = nemo_clamp_relu_sqr(h[(size_t) i], clamp_c);
    const int dn_waves = (ff_loc >= 1024) ? 8 : 4;
    nemo_hq_packed_mv_ref(dn_qt, packed_dn, h.data(), out_lat, ff_loc, moe_latent, dn_waves);
    for (int i = 0; i < moe_latent; ++i) out_lat[i] *= w_route;
}

// End-to-end ggml reference for one NemoChonk HQ expert directly from raw GGUF blocks (with slice row0/k0)
inline void nemo_hq_expert_eval_ggml_ref(
    NemoExpQuant up_qt, NemoExpQuant dn_qt,
    const uint8_t * raw_up, const uint8_t * raw_dn,
    int moe_latent, int ff_full, int row0, int k0, int ff_loc,
    const float * lat_in, float w_route, float clamp_c, float * out_lat) {
    auto deq_row = [](NemoExpQuant qt, const uint8_t * r, int K, float * dst) {
        if (qt == NEMO_EXP_QT_Q5_K) nemo_dequant_q5k_row_ggml(r, K, dst);
        else if (qt == NEMO_EXP_QT_Q6_K) nemo_dequant_q6k_row_ggml(r, K, dst);
        else if (qt == NEMO_EXP_QT_Q8_0) nemo_dequant_q8_0_row_ggml(r, K, dst);
    };
    auto row_b = [](NemoExpQuant qt, int K) -> size_t {
        if (qt == NEMO_EXP_QT_Q5_K) return (size_t) (K / 256) * NEMO_RAW_Q5K_BYTES;
        if (qt == NEMO_EXP_QT_Q6_K) return (size_t) (K / 256) * NEMO_RAW_Q6K_BYTES;
        return (size_t) (K / 32) * NEMO_RAW_Q8_0_BYTES;
    };
    const size_t up_rb = row_b(up_qt, moe_latent);
    const size_t dn_rb = row_b(dn_qt, ff_full);
    std::vector<float> tmp_u((size_t) moe_latent), tmp_d((size_t) ff_full), h((size_t) ff_loc);
    for (int i = 0; i < ff_loc; ++i) {
        deq_row(up_qt, raw_up + (size_t) (row0 + i) * up_rb, moe_latent, tmp_u.data());
        double s = 0.0;
        for (int k = 0; k < moe_latent; ++k) s += (double) tmp_u[(size_t) k] * (double) lat_in[k];
        h[(size_t) i] = nemo_clamp_relu_sqr((float) s, clamp_c);
    }
    for (int o = 0; o < moe_latent; ++o) {
        deq_row(dn_qt, raw_dn + (size_t) o * dn_rb, ff_full, tmp_d.data());
        double s = 0.0;
        for (int k = 0; k < ff_loc; ++k) s += (double) tmp_d[(size_t) (k0 + k)] * (double) h[(size_t) k];
        out_lat[o] = (float) s * w_route;
    }
}

// Self-contained host-only parity self-test across Q5_K, Q6_K, and Q8_0 (returns true iff max relative err < 1e-4).
inline bool nemo_hq_tier_self_test(double * max_err_out = nullptr) {
    constexpr int LAT = 256, FF_FULL = 512, FF_LOC = 256;
    std::vector<float> lat_in(LAT);
    for (int i = 0; i < LAT; ++i) lat_in[(size_t) i] = std::sin((float) (i + 1) * 0.13f) * 0.5f;

    double worst = 0.0;
    const NemoExpQuant qts[3] = {NEMO_EXP_QT_Q5_K, NEMO_EXP_QT_Q6_K, NEMO_EXP_QT_Q8_0};
    for (NemoExpQuant qt : qts) {
        const size_t up_rb = (qt == NEMO_EXP_QT_Q5_K) ? (LAT / 256) * NEMO_RAW_Q5K_BYTES
                           : (qt == NEMO_EXP_QT_Q6_K) ? (LAT / 256) * NEMO_RAW_Q6K_BYTES
                                                      : (LAT / 32) * NEMO_RAW_Q8_0_BYTES;
        const size_t dn_rb = (qt == NEMO_EXP_QT_Q5_K) ? (FF_FULL / 256) * NEMO_RAW_Q5K_BYTES
                           : (qt == NEMO_EXP_QT_Q6_K) ? (FF_FULL / 256) * NEMO_RAW_Q6K_BYTES
                                                      : (FF_FULL / 32) * NEMO_RAW_Q8_0_BYTES;
        std::vector<uint8_t> raw_up((size_t) FF_FULL * up_rb), raw_dn((size_t) LAT * dn_rb);
        uint32_t st = 0x12345678u ^ ((uint32_t) qt * 0x9E3779B9u);
        auto next_u8 = [&]() -> uint8_t { st = st * 1664525u + 1013904223u; return (uint8_t) (st >> 24); };
        auto fill_blocks = [&](std::vector<uint8_t> & buf, size_t rb, int n_rows) {
            const uint16_t d_small = nemo_f32_to_f16(0.001f);
            const uint16_t dm_small = nemo_f32_to_f16(0.0005f);
            for (int r = 0; r < n_rows; ++r) {
                uint8_t * row = buf.data() + (size_t) r * rb;
                for (size_t i = 0; i < rb; ++i) row[i] = next_u8();
                if (qt == NEMO_EXP_QT_Q5_K) {
                    for (size_t b = 0; b < rb; b += NEMO_RAW_Q5K_BYTES) {
                        std::memcpy(row + b, &d_small, 2u);
                        std::memcpy(row + b + 2u, &dm_small, 2u);
                    }
                } else if (qt == NEMO_EXP_QT_Q6_K) {
                    for (size_t b = 0; b < rb; b += NEMO_RAW_Q6K_BYTES) {
                        std::memcpy(row + b + 208u, &d_small, 2u);
                    }
                } else {
                    for (size_t b = 0; b < rb; b += NEMO_RAW_Q8_0_BYTES) {
                        std::memcpy(row + b, &d_small, 2u);
                    }
                }
            }
        };
        fill_blocks(raw_up, up_rb, FF_FULL);
        fill_blocks(raw_dn, dn_rb, LAT);

        std::vector<uint8_t> p_up(nemo_exp_mat_bytes(qt, LAT, FF_LOC));
        std::vector<uint8_t> p_dn(nemo_exp_mat_bytes(qt, FF_LOC, LAT));
        nemo_repack_hq_slice(qt, raw_up.data(), LAT, FF_LOC, 0, LAT, FF_LOC, p_up.data());
        nemo_repack_hq_slice(qt, raw_dn.data(), FF_FULL, 0, FF_LOC, FF_LOC, LAT, p_dn.data());

        std::vector<float> out_p(LAT), out_ref(LAT);
        nemo_hq_expert_eval_packed(qt, qt, p_up.data(), p_dn.data(), lat_in.data(), 0.35f, 16.0f, LAT, FF_LOC, out_p.data());
        nemo_hq_expert_eval_ggml_ref(qt, qt, raw_up.data(), raw_dn.data(), LAT, FF_FULL, FF_LOC, FF_LOC, FF_LOC,
                                     lat_in.data(), 0.35f, 16.0f, out_ref.data());
        for (int i = 0; i < LAT; ++i) {
            if (!std::isfinite(out_p[(size_t) i]) || !std::isfinite(out_ref[(size_t) i])) return false;
            const double scale = std::max(1.0, (double) std::fabs(out_ref[(size_t) i]));
            worst = std::max(worst, (double) std::fabs(out_p[(size_t) i] - out_ref[(size_t) i]) / scale);
        }
    }
    if (max_err_out) *max_err_out = worst;
    return worst < 1e-4;
}

} // namespace g9
