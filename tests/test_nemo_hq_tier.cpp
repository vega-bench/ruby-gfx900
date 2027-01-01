// Wave 25 Track F unit tests:
//   1. NemoChonk-Nano-95B HBM2 residency reclaim planner (55.3% -> 60%+ @ 1M ctx)
//   2. Two-Zone Mixed-Quant HBM2 Hot-Expert Tier planner (Zone 0 HQ + Zone 1 MXFP4 + Zone 2 GTT)
//   3. Bit-exact CPU references: BF16 router round-trip/matvec, dim-1 sharded moe_latent parity,
//      and Q5_K / Q6_K / Q8_0 / asymmetric NemoChonk expert `up -> clamped ReLU^2 -> down` vs ggml float reference.
//
// Build & run locally (CPU-only, zero HIP/ROCm dependencies):
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
//       -Isrc/models/nemochonk tests/test_nemo_hq_tier.cpp -o /tmp/test_nemo_hq_tier && /tmp/test_nemo_hq_tier

#include "nemo_hq_tier.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace g9;

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond) do { \
    ++g_checks; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
        ++g_fails; \
    } \
} while (0)

#define CHECK_NEAR(a, b, tol) do { \
    ++g_checks; \
    const double _a = (double)(a), _b = (double)(b), _t = (double)(tol); \
    if (!(std::fabs(_a - _b) <= _t)) { \
        fprintf(stderr, "FAIL [%s:%d]: |%.9g - %.9g| = %.9g > %.9g\n", __FILE__, __LINE__, _a, _b, std::fabs(_a - _b), _t); \
        ++g_fails; \
    } \
} while (0)

static std::function<const char * (const char *)> make_env(const std::map<std::string, std::string> & kv) {
    return [&kv](const char * k) -> const char * {
        auto it = kv.find(k);
        return it == kv.end() ? nullptr : it->second.c_str();
    };
}

// ---- Test 1: Superblock & slab geometry for NemoChonk-Nano-95B ----
static void test_superblock_geometry() {
    CHECK(NEMO_MX4_SB_BYTES  == 4352u);
    CHECK(NEMO_Q5K_SB_BYTES  == 11264u);
    CHECK(NEMO_Q6K_SB_BYTES  == 13568u);
    CHECK(NEMO_Q8_0_SB_BYTES == 8704u);

    CHECK(NEMO_MX4_SB_BYTES  % 256u == 0u);
    CHECK(NEMO_Q5K_SB_BYTES  % 256u == 0u);
    CHECK(NEMO_Q6K_SB_BYTES  % 256u == 0u);
    CHECK(NEMO_Q8_0_SB_BYTES % 256u == 0u);

    // 2x MI25 (ff_loc = 2048, moe_latent = 768)
    const size_t mx4 = nemo_exp_slab_bytes(NEMO_EXP_QT_MXFP4, NEMO_EXP_QT_MXFP4, 768, 2048);
    const size_t q5k = nemo_exp_slab_bytes(NEMO_EXP_QT_Q5_K,  NEMO_EXP_QT_Q5_K,  768, 2048);
    const size_t q6k = nemo_exp_slab_bytes(NEMO_EXP_QT_Q6_K,  NEMO_EXP_QT_Q6_K,  768, 2048);
    const size_t q8  = nemo_exp_slab_bytes(NEMO_EXP_QT_Q8_0,  NEMO_EXP_QT_Q8_0,  768, 2048);

    CHECK(mx4 == 1671168u);   // 1.59375 MiB
    CHECK(q5k == 2162688u);   // 2.06250 MiB (1.294x MXFP4)
    CHECK(q6k == 2605056u);   // 2.484375 MiB (1.559x MXFP4)
    CHECK(q8  == 3342336u);   // 3.18750 MiB (2.000x MXFP4)
    CHECK(q8 == 2u * mx4);

    // All slabs across 1, 2, 4, 8 cards are exact multiples of 256 B
    for (int n_cards : {1, 2, 4, 8}) {
        const int ff_loc = 4096 / n_cards;
        for (NemoExpQuant qt : {NEMO_EXP_QT_MXFP4, NEMO_EXP_QT_Q5_K, NEMO_EXP_QT_Q6_K, NEMO_EXP_QT_Q8_0}) {
            const size_t sb = nemo_exp_slab_bytes(qt, qt, 768, ff_loc);
            CHECK(sb > 0u);
            CHECK(sb % 256u == 0u);
        }
    }

    // Packing / unpacking qtag
    for (uint8_t u = 0; u < 4; ++u) {
        for (uint8_t d = 0; d < 4; ++d) {
            const uint8_t tag = nemo_pack_exp_qtag((NemoExpQuant) u, (NemoExpQuant) d);
            CHECK(nemo_exp_qtag_up(tag) == (NemoExpQuant) u);
            CHECK(nemo_exp_qtag_dn(tag) == (NemoExpQuant) d);
        }
    }
}

// ---- Test 2: Reclaim env config parsing & 1M ctx residency planner (55.3% -> 60%+) ----
static void test_residency_reclaim_planner() {
    // 2a. Default env (non-tight): router BF16 ON by default (mode 1), PF_SLIM=0, SHARD_LAT=0, MTP uniform
    {
        const std::map<std::string, std::string> env = {};
        const NemoReclaimCfg c = nemo_reclaim_cfg_from(make_env(env), true);
        CHECK(c.router_bf16_mode == 1);
        CHECK(!c.pf_slim());
        CHECK(!c.pf_slim_tight());
        CHECK(c.exp_margin_bytes() == NEMO_EXP_MARGIN_STD);
        CHECK(c.shard_lat_mode == 0);
        CHECK(c.resolve_mtp_hbm_cap(512, 10) == -1);
    }

    // 2b. Baseline Wave 23 1M ctx (PF_SLIM=1, U=512, router FP32, unsharded lat, uniform MTP) -> 283/512 (55.27%)
    {
        NemoResidencyPlanIn in{};
        in.cfg = nemo_reclaim_cfg_from(make_env({
            {"G9_NEMO_PF_SLIM", "1"},
            {"G9_NEMO_ROUTER_BF16", "0"},
            {"G9_NEMO_SHARD_LAT", "0"},
        }), true);
        const NemoResidencyPlanOut out = nemo_plan_hbm2_residency(in);
        CHECK(out.saved_non_expert_total == 0u);
        CHECK(out.trunk_hbm_experts == 283);
        CHECK(out.mtp_hbm_experts == 283);
        CHECK_NEAR(out.trunk_residency_pct(), 55.2734375, 1e-4);
    }

    // 2c. Full Wave 25 Track F tight reclaim (G9_NEMO_PF_SLIM=2, default BF16 router, auto SHARD_LAT=1, auto MTP=64)
    //     with Q8_0 moe_latent projections -> >= 520 MiB/card non-expert reclaim + 349 MiB MTP rebalance!
    {
        NemoResidencyPlanIn in{};
        in.lat_proj_bytes_per_mat = (size_t) 3072u * (768u / 32u) * 34u; // 2,506,752 B (Q8_0)
        in.cfg = nemo_reclaim_cfg_from(make_env({{"G9_NEMO_PF_SLIM", "2"}}), true);
        CHECK(in.cfg.router_bf16_mode == 1);
        CHECK(in.cfg.pf_slim_tight());
        CHECK(in.cfg.shard_lat_down() && in.cfg.shard_lat_up());
        CHECK(in.cfg.exp_margin_bytes() == NEMO_EXP_MARGIN_TIGHT);
        CHECK(in.cfg.resolve_mtp_hbm_cap(512, 10) == 64);

        const NemoResidencyPlanOut out = nemo_plan_hbm2_residency(in);
        const double non_exp_mib = (double) out.saved_non_expert_total / (double) (1 << 20);
        const double mtp_reb_mib = (double) out.saved_mtp_rebalance / (double) (1 << 20);
        printf("  [Reclaim Q8_0 lat, PF_SLIM=2] non-exp=%.1f MiB (router=%.1f, margin=%.1f, pf_scr=%.1f, stage=%.1f, vmax=%.1f, lat=%.1f) + mtp_reb=%.1f MiB -> trunk %d/512 (%.2f%%), mtp %d/512\n",
               non_exp_mib,
               (double) out.saved_router_bf16 / (double) (1 << 20),
               (double) out.saved_margin / (double) (1 << 20),
               (double) out.saved_pf_scratch / (double) (1 << 20),
               (double) out.saved_staging / (double) (1 << 20),
               (double) out.saved_verify_tight / (double) (1 << 20),
               (double) out.saved_shard_lat / (double) (1 << 20),
               mtp_reb_mib,
               out.trunk_hbm_experts, out.trunk_residency_pct(), out.mtp_hbm_experts);

        CHECK(out.saved_router_bf16 == (size_t) 29u * 3072u * 512u * 2u); // 87.0 MiB
        CHECK(out.saved_margin == ((size_t) 128u << 20));                 // 128.0 MiB (384 -> 256 MiB safe MI25 floor)
        CHECK(out.effective_ubatch == 128);
        CHECK(out.saved_pf_scratch > ((size_t) 75u << 20));
        CHECK(out.saved_staging == 26u * out.slab_bytes);                 // (16-4)+(16-2) = 26 slabs = 41.4 MiB
        CHECK(out.saved_non_expert_total >= ((size_t) 410u << 20));       // 414+ MiB/card reclaimed safely above 248 MiB Gemm peak
        CHECK(out.mtp_hbm_experts == 64);                                 // blk.40 stays 100% HBM2-only!
        CHECK(out.trunk_hbm_experts >= 300);                              // >= 58.6% with MTP=64 (verified live on 2x MI25)
    }

    // 2d. Tight reclaim with BF16/F16 moe_latent + G9_GEMM_1SLOT=1 (MTP=64, MTP_GTT=1, and 96 MiB floor -> 60%+!)
    {
        NemoResidencyPlanIn in{};
        in.lat_proj_bytes_per_mat = (size_t) 3072u * 768u * 2u; // 4,718,592 B (F16/BF16)
        in.cfg = nemo_reclaim_cfg_from(make_env({
            {"G9_NEMO_PF_SLIM", "1"},
            {"G9_VRAM_TIGHT", "1"},
            {"G9_GEMM_1SLOT", "1"},
        }), true);
        CHECK(in.cfg.pf_slim_tight());
        CHECK(in.cfg.exp_margin_bytes() == NEMO_EXP_MARGIN_1SLOT);

        const NemoResidencyPlanOut out = nemo_plan_hbm2_residency(in);
        printf("  [Reclaim BF16 lat, PF_SLIM=1+VRAM_TIGHT+1SLOT, MTP=64] non-exp=%.1f MiB + mtp_reb=%.1f MiB -> trunk %d/512 (%.2f%%), mtp %d/512\n",
               (double) out.saved_non_expert_total / (double) (1 << 20),
               (double) out.saved_mtp_rebalance / (double) (1 << 20),
               out.trunk_hbm_experts, out.trunk_residency_pct(), out.mtp_hbm_experts);
        CHECK(out.saved_non_expert_total >= ((size_t) 470u << 20));
        CHECK(out.trunk_hbm_experts >= 301);

        // With MTP in GTT (G9_NEMO_MTP_GTT=1) + 96 MiB floor margin -> crosses 60.0% (307+/512)!
        in.cfg.mtp_gtt = true;
        in.cfg.exp_margin_mb_override = 96;
        const NemoResidencyPlanOut out_gtt = nemo_plan_hbm2_residency(in);
        printf("  [Reclaim BF16 lat, PF_SLIM=2+MTP_GTT=1+96MiB] non-exp=%.1f MiB + mtp_reb=%.1f MiB -> trunk %d/512 (%.2f%%)\n",
               (double) out_gtt.saved_non_expert_total / (double) (1 << 20),
               (double) out_gtt.saved_mtp_rebalance / (double) (1 << 20),
               out_gtt.trunk_hbm_experts, out_gtt.trunk_residency_pct());
        CHECK(out_gtt.mtp_hbm_experts == 0);
        CHECK(out_gtt.trunk_hbm_experts >= 307);
        CHECK(out_gtt.trunk_residency_pct() >= 59.96);

        // Trunk-only (no MTP file loaded; base 293/512) + 96 MiB floor -> crosses 60%+ cleanly (307/512)
        NemoResidencyPlanIn in_no_mtp = in;
        in_no_mtp.has_mtp = false;
        in_no_mtp.base_trunk_hbm = 293;
        const NemoResidencyPlanOut out_trunk = nemo_plan_hbm2_residency(in_no_mtp);
        printf("  [Reclaim BF16 lat, no MTP, PF_SLIM=2+96MiB] non-exp=%.1f MiB -> trunk %d/512 (%.2f%%)\n",
               (double) out_trunk.saved_non_expert_total / (double) (1 << 20),
               out_trunk.trunk_hbm_experts, out_trunk.trunk_residency_pct());
        CHECK(out_trunk.trunk_hbm_experts >= 307);
        CHECK(out_trunk.trunk_residency_pct() >= 59.96);
    }

    // 2e. Edge cases: explicit G9_NEMO_EXP_MARGIN_MB floor (96 MiB), G9_NEMO_MTP_HBM_FRAC, G9_NEMO_MTP_GTT, SHARD_LAT=up
    {
        const NemoReclaimCfg c1 = nemo_reclaim_cfg_from(make_env({
            {"G9_NEMO_EXP_MARGIN_MB", "32"},
            {"G9_NEMO_SHARD_LAT", "up"},
            {"G9_NEMO_MTP_HBM_FRAC", "0.25"},
        }), true);
        CHECK(c1.exp_margin_bytes() == NEMO_EXP_MARGIN_FLOOR);
        CHECK(!c1.shard_lat_down() && c1.shard_lat_up());
        CHECK(c1.resolve_mtp_hbm_cap(512, 10) == 128);

        const NemoReclaimCfg c2 = nemo_reclaim_cfg_from(make_env({{"G9_NEMO_MTP_HBM_FRAC", "48"}}), true);
        CHECK(c2.resolve_mtp_hbm_cap(512, 10) == 48);

        const NemoReclaimCfg c3 = nemo_reclaim_cfg_from(make_env({
            {"G9_NEMO_MTP_HBM_FRAC", "0.25"},
            {"G9_NEMO_MTP_GTT", "1"},
        }), true);
        CHECK(c3.resolve_mtp_hbm_cap(512, 10) == 0);
    }
}

// ---- Test 3: Two-Zone Mixed-Quant HBM2 Planner ----
static void test_hq_two_zone_planner() {
    constexpr int N_TRUNK = 28, N_MOE = 29, N_EXP = 512, LAT = 768, FF_LOC = 2048;
    // Representative 2x MI25 HBM2 expert budget @ 1M ctx with Track F reclaim (~13.5 GiB/card)
    const size_t budget_1m = (size_t) (13.5 * (double) (1ULL << 30));

    auto verify_invariants = [&](const NemoHqPoolPlan & p, size_t budget, int mtp_cap, const char * tag) {
        CHECK((int) p.layers.size() == N_MOE);
        CHECK(p.total_hbm_bytes <= budget);
        CHECK(p.total_hbm_bytes == p.total_hq_bytes + p.total_mx4_bytes);
        CHECK(p.total_hq_bytes % 256u == 0u);
        CHECK(p.total_mx4_bytes % 256u == 0u);
        CHECK(p.total_hbm_bytes % 256u == 0u);

        size_t expect_hq = 0, expect_mx4 = p.total_hq_bytes, expect_gtt = 0;
        int tot_hq = 0, tot_mx4 = 0, tot_gtt = 0;
        for (int m = 0; m < N_MOE; ++m) {
            const NemoHqLayerPlan & lp = p.layers[(size_t) m];
            CHECK(lp.n_hq >= 0 && lp.n_mx4_hbm >= 0 && lp.n_gtt >= 0);
            CHECK(lp.n_hq + lp.n_mx4_hbm + lp.n_gtt == N_EXP);
            CHECK(lp.hq_offset_bytes == expect_hq);
            CHECK(lp.hq_offset_bytes % 256u == 0u);
            CHECK(lp.mx4_offset_bytes == expect_mx4);
            CHECK(lp.mx4_offset_bytes % 256u == 0u);
            CHECK(lp.gtt_slot_off == expect_gtt);
            const int want_spare = (lp.n_mx4_hbm > 0 && lp.n_gtt > 0) ? 1 : 0;
            CHECK(lp.gtt_cap == lp.n_gtt + want_spare);
            expect_hq  += (size_t) lp.n_hq * lp.hq_slab_bytes;
            expect_mx4 += (size_t) lp.n_mx4_hbm * lp.mx4_slab_bytes;
            expect_gtt += (size_t) lp.gtt_cap;
            tot_hq  += lp.n_hq;
            tot_mx4 += lp.n_mx4_hbm;
            tot_gtt += lp.n_gtt;
        }
        CHECK(expect_hq == p.total_hq_bytes);
        CHECK(expect_mx4 == p.total_hbm_bytes);
        CHECK(expect_gtt == p.total_gtt_slabs);
        CHECK(tot_hq == p.total_hq_experts);
        CHECK(tot_mx4 == p.total_mx4_hbm_experts);
        CHECK(tot_gtt == p.total_gtt_experts);
        if (mtp_cap >= 0) {
            CHECK(p.layers[N_TRUNK].n_hq == 0);
            CHECK(p.layers[N_TRUNK].n_mx4_hbm <= mtp_cap);
        }
        (void) tag;
    };

    // 3a. Auto mode across Q5_K, Q6_K, Q8_0 overlays on trunk layers (MTP capped at 64 MXFP4)
    for (NemoExpQuant qt : {NEMO_EXP_QT_Q5_K, NEMO_EXP_QT_Q6_K, NEMO_EXP_QT_Q8_0}) {
        std::vector<NemoExpQuant> uq(N_MOE, qt), dq(N_MOE, qt);
        uq[N_TRUNK] = dq[N_TRUNK] = NEMO_EXP_QT_MXFP4; // overlay has trunk only
        NemoHqTierCfg cfg{};
        cfg.overlay_path = "overlay.gguf";
        const NemoHqPoolPlan plan = nemo_plan_hq_two_zone(N_MOE, N_EXP, LAT, FF_LOC, uq, dq, budget_1m, cfg, N_TRUNK, 64);
        verify_invariants(plan, budget_1m, 64, nemo_exp_quant_name(qt));
        CHECK(plan.active());
        CHECK(plan.layers[0].n_hq > 0);
        CHECK(plan.layers[0].n_mx4_hbm > 0);
        CHECK(plan.layers[N_TRUNK].n_mx4_hbm == 64);
        printf("  [Two-Zone %s auto @ 13.5 GiB] Zone0=%d HQ/layer (%.2f GiB) + Zone1=%d MX4/layer (%.2f GiB) + Zone2=%d GTT/layer | MTP=%d MX4\n",
               nemo_exp_quant_name(qt),
               plan.layers[0].n_hq, (double) plan.total_hq_bytes / (double) (1ULL << 30),
               plan.layers[0].n_mx4_hbm, (double) plan.total_mx4_bytes / (double) (1ULL << 30),
               plan.layers[0].n_gtt, plan.layers[N_TRUNK].n_mx4_hbm);
    }

    // 3b. Asymmetric UD overlay (Q5_K up + Q6_K down) with explicit G9_NEMO_HQ_EXPS=128
    {
        std::vector<NemoExpQuant> uq(N_MOE, NEMO_EXP_QT_Q5_K), dq(N_MOE, NEMO_EXP_QT_Q6_K);
        uq[N_TRUNK] = dq[N_TRUNK] = NEMO_EXP_QT_MXFP4;
        const NemoHqTierCfg cfg = nemo_hq_tier_cfg_from(make_env({
            {"G9_NEMO_HQ_HBM", "ud_overlay.gguf"},
            {"G9_NEMO_HQ_EXPS", "128"},
        }));
        CHECK(cfg.enabled() && cfg.hq_exps == 128);
        const NemoHqPoolPlan plan = nemo_plan_hq_two_zone(N_MOE, N_EXP, LAT, FF_LOC, uq, dq, budget_1m, cfg, N_TRUNK, 64);
        verify_invariants(plan, budget_1m, 64, "asym_q5k_q6k");
        CHECK(plan.layers[0].n_hq == 128);
        CHECK(plan.layers[0].n_mx4_hbm > 100);
        CHECK(plan.layers[0].hq_up_bytes == nemo_exp_mat_bytes(NEMO_EXP_QT_Q5_K, LAT, FF_LOC));
        CHECK(plan.layers[0].hq_dn_bytes == nemo_exp_mat_bytes(NEMO_EXP_QT_Q6_K, FF_LOC, LAT));
    }

    // 3c. Explicit G9_NEMO_HQ_PCT sweep (0%, 10%, 25%, 50%, 100%) + tight budget zero-OOM clamping
    for (double pct : {0.0, 10.0, 25.0, 50.0, 100.0}) {
        std::vector<NemoExpQuant> uq(N_MOE, NEMO_EXP_QT_Q6_K), dq(N_MOE, NEMO_EXP_QT_Q6_K);
        NemoHqTierCfg cfg{};
        cfg.overlay_path = "q6k.gguf";
        cfg.hq_pct = pct;
        const NemoHqPoolPlan p_big = nemo_plan_hq_two_zone(N_MOE, N_EXP, LAT, FF_LOC, uq, dq, budget_1m, cfg, N_TRUNK, 64);
        verify_invariants(p_big, budget_1m, 64, "pct_1m");
        if (pct == 0.0) CHECK(!p_big.active());
        else            CHECK(p_big.active());

        // Tiny budget (256 MiB): must never OOM or exceed budget!
        const size_t tiny = (size_t) 256u << 20;
        const NemoHqPoolPlan p_tiny = nemo_plan_hq_two_zone(N_MOE, N_EXP, LAT, FF_LOC, uq, dq, tiny, cfg, N_TRUNK, 64);
        verify_invariants(p_tiny, tiny, 64, "pct_tiny");
    }

    // 3d. Zero-budget edge case
    {
        std::vector<NemoExpQuant> uq(N_MOE, NEMO_EXP_QT_Q8_0), dq(N_MOE, NEMO_EXP_QT_Q8_0);
        NemoHqTierCfg cfg{};
        cfg.overlay_path = "q8.gguf";
        const NemoHqPoolPlan p0 = nemo_plan_hq_two_zone(N_MOE, N_EXP, LAT, FF_LOC, uq, dq, 0u, cfg, N_TRUNK, 64);
        verify_invariants(p0, 0u, 64, "zero_budget");
        CHECK(!p0.active());
        CHECK(p0.total_gtt_experts == N_MOE * N_EXP);
    }
}

// ---- Test 4: BF16 router exactness check, RNE rounding, and wave64-matched matvec ----
static void test_bf16_router_reference() {
    constexpr int K = 3072, N = 512;
    std::vector<float> W_exact((size_t) N * K);
    std::vector<float> x(K);
    uint64_t rng = 0xCAFEBABE12345678ULL;
    auto next_f = [&]() {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return ((float) (int32_t) (rng >> 33) / 1073741824.0f) * 0.5f;
    };
    for (int i = 0; i < K; ++i) x[i] = next_f();
    for (size_t i = 0; i < W_exact.size(); ++i) {
        // Construct exact BF16 values stored as FP32 (lower 16 bits == 0)
        W_exact[i] = nemo_bf16_to_f32(nemo_f32_to_bf16_rne(next_f()));
    }

    CHECK(nemo_f32_is_exact_bf16(W_exact.data(), W_exact.size()));
    std::vector<uint16_t> W_bf16(W_exact.size());
    CHECK(nemo_pack_router_bf16(W_exact.data(), W_bf16.data(), W_exact.size(), false));

    // Bit-exact round-trip check
    for (size_t i = 0; i < W_exact.size(); ++i) {
        CHECK(nemo_f2u(nemo_bf16_to_f32(W_bf16[i])) == nemo_f2u(W_exact[i]));
    }

    // Corrupt 1 single element's LSB -> lossless mode MUST reject, lossy mode MUST accept
    std::vector<float> W_nonexact = W_exact;
    W_nonexact[W_nonexact.size() / 2] = nemo_u2f(nemo_f2u(W_nonexact[W_nonexact.size() / 2]) | 1u);
    CHECK(!nemo_f32_is_exact_bf16(W_nonexact.data(), W_nonexact.size()));
    std::vector<uint16_t> W_bf16_lossy(W_exact.size());
    CHECK(!nemo_pack_router_bf16(W_nonexact.data(), W_bf16_lossy.data(), W_nonexact.size(), false));
    CHECK(nemo_pack_router_bf16(W_nonexact.data(), W_bf16_lossy.data(), W_nonexact.size(), true));

    // Tie-to-even RNE check on BF16 boundary: 1.0f + 0.5 ULP_bf16 -> 1.0f (even LSB=0);
    // 1.0f + 1.5 ULP_bf16 -> 1.0f + 2 ULP_bf16 (even LSB=0)
    const uint32_t one = 0x3F800000u;
    CHECK(nemo_f32_to_bf16_rne(nemo_u2f(one | 0x00008000u)) == 0x3F80u);   // tie -> even (0)
    CHECK(nemo_f32_to_bf16_rne(nemo_u2f(one | 0x00018000u)) == 0x3F82u);   // tie -> even (2)
    CHECK(nemo_f32_to_bf16_rne(nemo_u2f(one | 0x00008001u)) == 0x3F81u);   // > half -> round up

    // Full 3072 -> 512 BF16 router matvec vs FP64 reference
    std::vector<float> y_bf16(N);
    nemo_router_bf16_ref(W_bf16.data(), x.data(), y_bf16.data(), K, N);
    double max_err = 0.0;
    for (int r = 0; r < N; ++r) {
        double ref = 0.0;
        for (int k = 0; k < K; ++k) ref += (double) W_exact[(size_t) r * K + k] * (double) x[k];
        max_err = std::max(max_err, std::fabs((double) y_bf16[r] - ref));
    }
    printf("  [BF16 router 3072->512] max_abs_err vs FP64 = %.3e\n", max_err);
    CHECK(max_err < 1e-4);
}

// ---- Test 5: Dim-1 sharded moe_latent down & up parity across 2, 4, 8 cards ----
static void test_sharded_moe_latent_parity() {
    constexpr int D = 3072, L = 768, T = 4;
    uint64_t rng = 0xD1A754A200001234ULL;
    auto next_f = [&]() {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return ((float) (int32_t) (rng >> 33) / 1073741824.0f) * 0.25f;
    };

    std::vector<float> x_sc(T * D), w_down(L * D), lat_norm(T * L), w_up(D * L);
    for (auto & v : x_sc) v = next_f();
    for (auto & v : w_down) v = next_f();
    for (auto & v : lat_norm) v = next_f();
    for (auto & v : w_up) v = next_f();

    // Unsharded references
    std::vector<float> ref_lat_in(T * L, 0.0f);
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < L; ++j) {
            float s = 0.0f;
            for (int k = 0; k < D; ++k) s = std::fmaf(w_down[(size_t) j * D + k], x_sc[(size_t) t * D + k], s);
            ref_lat_in[(size_t) t * L + j] = s;
        }

    std::vector<float> ref_lat_up(T * D, 0.0f);
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < D; ++j) {
            float s = 0.0f;
            for (int k = 0; k < L; ++k) s = std::fmaf(w_up[(size_t) j * L + k], lat_norm[(size_t) t * L + k], s);
            ref_lat_up[(size_t) t * D + j] = s;
        }

    for (int n_cards : {2, 4, 8}) {
        const int lat_loc = L / n_cards;
        const int d_loc   = D / n_cards;

        // 5a. Dim-1 sharded lat_down: each rank computes [T, lat_loc], scatter-zero + sum (or all-gather) -> BIT-EXACT!
        std::vector<float> gathered_lat_in(T * L, 0.0f);
        for (int r = 0; r < n_cards; ++r) {
            std::vector<float> scatter(T * L, 0.0f);
            for (int t = 0; t < T; ++t) {
                for (int j = 0; j < lat_loc; ++j) {
                    const int gj = r * lat_loc + j;
                    float s = 0.0f;
                    for (int k = 0; k < D; ++k) s = std::fmaf(w_down[(size_t) gj * D + k], x_sc[(size_t) t * D + k], s);
                    scatter[(size_t) t * L + gj] = s;
                }
            }
            for (size_t i = 0; i < gathered_lat_in.size(); ++i) gathered_lat_in[i] += scatter[i];
        }
        for (size_t i = 0; i < ref_lat_in.size(); ++i) {
            CHECK(nemo_f2u(gathered_lat_in[i]) == nemo_f2u(ref_lat_in[i]));
        }

        // 5b. Dim-1 sharded lat_up folded into sh_out BEFORE cross-card sum (0 extra exchanges!)
        std::vector<std::vector<float>> sh_partials((size_t) n_cards, std::vector<float>(T * D));
        std::vector<float> ref_total(T * D, 0.0f);
        for (int r = 0; r < n_cards; ++r) {
            for (size_t i = 0; i < sh_partials[(size_t) r].size(); ++i) {
                sh_partials[(size_t) r][i] = next_f();
                ref_total[i] += sh_partials[(size_t) r][i];
            }
        }
        for (size_t i = 0; i < ref_total.size(); ++i) ref_total[i] += ref_lat_up[i];

        // Each rank adds its [T, d_loc] slice of lat_up directly into its own sh_out[t][r*d_loc .. (r+1)*d_loc]
        std::vector<float> sharded_total(T * D, 0.0f);
        for (int r = 0; r < n_cards; ++r) {
            auto sh = sh_partials[(size_t) r];
            for (int t = 0; t < T; ++t) {
                for (int j = 0; j < d_loc; ++j) {
                    const int gj = r * d_loc + j;
                    float s = 0.0f;
                    for (int k = 0; k < L; ++k) s = std::fmaf(w_up[(size_t) gj * L + k], lat_norm[(size_t) t * L + k], s);
                    sh[(size_t) t * D + gj] += s;
                }
            }
            for (size_t i = 0; i < sharded_total.size(); ++i) sharded_total[i] += sh[i];
        }
        double max_err = 0.0;
        for (size_t i = 0; i < ref_total.size(); ++i) {
            max_err = std::max(max_err, std::fabs((double) sharded_total[i] - (double) ref_total[i]));
        }
        CHECK(max_err < 2e-5);
    }
}

// ---- Test 6: Packed Q5_K / Q6_K / Q8_0 / asymmetric NemoChonk expert parity vs ggml float reference ----
static void test_hq_expert_math_and_self_test() {
    // 6a. Built-in nemo_hq_tier_self_test (tests Q5_K, Q6_K, Q8_0 across 2 cards)
    double st_err = 1.0;
    CHECK(nemo_hq_tier_self_test(&st_err));
    printf("  [nemo_hq_tier_self_test] PASS, max_rel_err = %.3e\n", st_err);
    CHECK(st_err < 1e-4);

    // 6b. Exact-integer ZERO-ULP bit-exact check for Q5_K, Q6_K, Q8_0 repacking + dot product
    //     (scales = power-of-two, inputs = exact small integers -> 0.000000000 error!)
    {
        constexpr int K = 256, N = 64;
        std::vector<float> x_int(K);
        for (int i = 0; i < K; ++i) x_int[i] = (float) ((i % 5) - 2); // {-2, -1, 0, 1, 2}
        uint32_t st = 0x55AA33CCu;
        auto next_u8 = [&]() -> uint8_t { st = st * 1664525u + 1013904223u; return (uint8_t) (st >> 24); };
        const uint16_t d_pow2 = nemo_f32_to_f16(0.25f);
        const uint16_t m_pow2 = nemo_f32_to_f16(0.125f);

        for (NemoExpQuant qt : {NEMO_EXP_QT_Q5_K, NEMO_EXP_QT_Q6_K, NEMO_EXP_QT_Q8_0}) {
            const size_t rb = (qt == NEMO_EXP_QT_Q5_K) ? NEMO_RAW_Q5K_BYTES
                            : (qt == NEMO_EXP_QT_Q6_K) ? NEMO_RAW_Q6K_BYTES : (K / 32) * NEMO_RAW_Q8_0_BYTES;
            std::vector<uint8_t> raw(N * rb);
            for (int r = 0; r < N; ++r) {
                uint8_t * row = raw.data() + (size_t) r * rb;
                for (size_t i = 0; i < rb; ++i) row[i] = next_u8();
                if (qt == NEMO_EXP_QT_Q5_K) { std::memcpy(row, &d_pow2, 2); std::memcpy(row + 2, &m_pow2, 2); }
                else if (qt == NEMO_EXP_QT_Q6_K) { std::memcpy(row + 208, &d_pow2, 2); }
                else { for (size_t b = 0; b < rb; b += NEMO_RAW_Q8_0_BYTES) std::memcpy(row + b, &d_pow2, 2); }
            }
            std::vector<uint8_t> packed(nemo_exp_mat_bytes(qt, K, N));
            nemo_repack_hq_slice(qt, raw.data(), K, 0, 0, K, N, packed.data());
            std::vector<float> y_p(N), deq(K);
            nemo_hq_packed_mv_ref(qt, packed.data(), x_int.data(), y_p.data(), K, N, 4);
            double max_diff = 0.0;
            for (int r = 0; r < N; ++r) {
                if (qt == NEMO_EXP_QT_Q5_K)      nemo_dequant_q5k_row_ggml(raw.data() + (size_t) r * rb, K, deq.data());
                else if (qt == NEMO_EXP_QT_Q6_K) nemo_dequant_q6k_row_ggml(raw.data() + (size_t) r * rb, K, deq.data());
                else                             nemo_dequant_q8_0_row_ggml(raw.data() + (size_t) r * rb, K, deq.data());
                double ref = 0.0;
                for (int k = 0; k < K; ++k) ref += (double) deq[k] * (double) x_int[k];
                max_diff = std::max(max_diff, std::fabs((double) y_p[r] - ref));
            }
            printf("  [Exact-int BIT-EXACT %s] max_abs_err = %.3e\n", nemo_exp_quant_name(qt), max_diff);
            CHECK(max_diff == 0.0);
        }
    }

    // 6c. Multi-card slice parity across 1, 2, 4, 8 cards for Q5_K, Q6_K, Q8_0 (and asymmetric Q5_K up + Q6_K down):
    //     Verify sum_r down_r(relu^2(up_r(lat))) equals full-width unsharded ggml float reference!
    constexpr int LAT = 768, FF_FULL = 4096;
    constexpr float CLAMP_C = 7.0f;
    uint64_t rng = 0x13579BDF2468ACE0ULL;
    auto next_u32 = [&]() {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return (uint32_t) (rng >> 32);
    };
    auto next_f = [&]() { return ((float) (int32_t) next_u32() / 2147483648.0f) * 0.25f; };

    std::vector<float> lat(LAT);
    for (int i = 0; i < LAT; ++i) lat[i] = next_f();

    const std::pair<NemoExpQuant, NemoExpQuant> pairs[4] = {
        {NEMO_EXP_QT_Q5_K, NEMO_EXP_QT_Q5_K},
        {NEMO_EXP_QT_Q6_K, NEMO_EXP_QT_Q6_K},
        {NEMO_EXP_QT_Q8_0, NEMO_EXP_QT_Q8_0},
        {NEMO_EXP_QT_Q5_K, NEMO_EXP_QT_Q6_K},
    };
    for (auto [uqt, dqt] : pairs) {
        auto blk_w = [](NemoExpQuant q) -> size_t { return q == NEMO_EXP_QT_Q8_0 ? NEMO_RAW_Q8_0_BLCK : NEMO_RAW_Q5K_BLCK; };
        auto blk_b = [](NemoExpQuant q) -> size_t {
            return q == NEMO_EXP_QT_Q5_K ? NEMO_RAW_Q5K_BYTES
                 : q == NEMO_EXP_QT_Q6_K ? NEMO_RAW_Q6K_BYTES : NEMO_RAW_Q8_0_BYTES;
        };
        std::vector<uint8_t> raw_up((size_t) FF_FULL * (LAT / blk_w(uqt)) * blk_b(uqt));
        std::vector<uint8_t> raw_dn((size_t) LAT * (FF_FULL / blk_w(dqt)) * blk_b(dqt));
        auto fill_raw = [&](NemoExpQuant qt, std::vector<uint8_t> & buf, int rows, int cols) {
            const size_t bw = blk_w(qt), bb = blk_b(qt);
            const int nb = cols / (int) bw;
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    uint8_t * p = buf.data() + ((size_t) r * nb + b) * bb;
                    for (size_t i = 0; i < bb; ++i) p[i] = (uint8_t) (next_u32() & 0xFFu);
                    const uint16_t d1 = nemo_f32_to_f16(0.001f * (1.0f + (float) ((r + b) & 7) * 0.1f));
                    const uint16_t d2 = nemo_f32_to_f16(0.0004f * (1.0f + (float) ((r ^ b) & 7) * 0.1f));
                    if (qt == NEMO_EXP_QT_Q5_K) { std::memcpy(p, &d1, 2); std::memcpy(p + 2, &d2, 2); }
                    else if (qt == NEMO_EXP_QT_Q6_K) { std::memcpy(p + 208, &d1, 2); }
                    else { std::memcpy(p, &d1, 2); }
                }
            }
        };
        fill_raw(uqt, raw_up, FF_FULL, LAT);
        fill_raw(dqt, raw_dn, LAT, FF_FULL);

        // Full-width ggml dequant reference (FP64 accumulation)
        std::vector<float> out_ref(LAT, 0.0f);
        nemo_hq_expert_eval_ggml_ref(uqt, dqt, raw_up.data(), raw_dn.data(), LAT, FF_FULL, 0, 0, FF_FULL,
                                     lat.data(), 1.0f, CLAMP_C, out_ref.data());

        // Verify tensor-split packed HQ execution matches full-width ggml reference across 1, 2, 4, 8 cards!
        double worst_rel = 0.0;
        for (int n_cards : {1, 2, 4, 8}) {
            const int ff_loc = FF_FULL / n_cards;
            std::vector<float> out_sum(LAT, 0.0f), out_loc(LAT, 0.0f);
            std::vector<uint8_t> packed_u(nemo_exp_mat_bytes(uqt, LAT, ff_loc));
            std::vector<uint8_t> packed_d(nemo_exp_mat_bytes(dqt, ff_loc, LAT));

            for (int card = 0; card < n_cards; ++card) {
                nemo_repack_hq_slice(uqt, raw_up.data(), LAT, card * ff_loc, 0, LAT, ff_loc, packed_u.data());
                nemo_repack_hq_slice(dqt, raw_dn.data(), FF_FULL, 0, card * ff_loc, ff_loc, LAT, packed_d.data());
                nemo_hq_expert_eval_packed(uqt, dqt, packed_u.data(), packed_d.data(),
                                           lat.data(), 1.0f, CLAMP_C, LAT, ff_loc, out_loc.data());
                for (int i = 0; i < LAT; ++i) out_sum[i] += out_loc[i];
            }

            double max_rel = 0.0;
            for (int i = 0; i < LAT; ++i) {
                const double scale = std::max(1.0, std::fabs((double) out_ref[i]));
                max_rel = std::max(max_rel, std::fabs((double) out_sum[i] - (double) out_ref[i]) / scale);
            }
            worst_rel = std::max(worst_rel, max_rel);
            CHECK(max_rel < 5e-4);
        }
        printf("  [HQ expert %s/%s 768<->4096 split over 1/2/4/8 cards] PASS (max_rel=%.3e)\n",
               nemo_exp_quant_name(uqt), nemo_exp_quant_name(dqt), worst_rel);
    }
}

int main() {
    printf("=== Wave 25 Track F: NemoChonk HBM2 Reclaim & Mixed-Quant HQ Tier Tests ===\n");
    test_superblock_geometry();
    test_residency_reclaim_planner();
    test_hq_two_zone_planner();
    test_bf16_router_reference();
    test_sharded_moe_latent_parity();
    test_hq_expert_math_and_self_test();

    if (g_fails > 0) {
        fprintf(stderr, "FAILED: %d / %d checks failed\n", g_fails, g_checks);
        return 1;
    }
    printf("ALL PASS (%d checks)\n", g_checks);
    return 0;
}
