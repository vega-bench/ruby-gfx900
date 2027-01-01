// Host-only unit tests for Nemotron-Cascade-3 multi-card balanced layer-cut planning
// and lossless speculative verify_n / commit_verify state tracking.
//
// Build & run (macOS / Linux, no HIP required):
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -Isrc/core -Isrc/models/nemotron-cascade3 \
//       tests/test_cascade3_plan.cpp -o /tmp/test_cascade3_plan && /tmp/test_cascade3_plan
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
//       -Isrc/core -Isrc/models/nemotron-cascade3 \
//       tests/test_cascade3_plan.cpp -o /tmp/test_cascade3_plan_asan && /tmp/test_cascade3_plan_asan
#define G9_CASCADE_HOST_ONLY
#include "cascade.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace g9;

static int g_checks = 0;
static int g_fails = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        ++g_checks;                                                                                \
        if (!(cond)) {                                                                             \
            ++g_fails;                                                                             \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                        \
        }                                                                                          \
    } while (0)

template <class Ex>
static bool throws_ex(const std::function<void()> &fn) {
    try {
        fn();
    } catch (const Ex &) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

// Realistic Cascade-3-30B-A3B profile builder for any quant (Q4_K_M, Q6_K, UD-Q6_K_XL, Q8_0).
struct QuantProfile {
    const char *name;
    double embed_mib; // exact token_embd.weight size (2688 x 131072)
    double head_mib;  // output.weight + output_norm.weight
    double ssm_mib;   // per SSM layer (23 layers)
    double attn_mib;  // per Attention layer (6 layers)
    double moe_mib;   // per 128-expert MoE layer (23 layers)
};

static void make_quant_profile(const QuantProfile &qp, std::vector<CascadeLayerCost> &layers, uint64_t &embed_b,
                               uint64_t &head_b, uint64_t &total_weights,
                               CascadeKvType kv_type = CascadeKvType::F16) {
    layers.resize(CASCADE_N_LAYER);
    constexpr double MiB = double(1ull << 20);
    embed_b = uint64_t(std::llround(qp.embed_mib * MiB));
    head_b = uint64_t(std::llround(qp.head_mib * MiB));
    total_weights = embed_b + head_b;
    for (int i = 0; i < CASCADE_N_LAYER; ++i) {
        const char k = CASCADE_LAYER_PATTERN[i];
        auto &lc = layers[i];
        lc.kind = k;
        if (k == 'S') {
            lc.weight_bytes = uint64_t(std::llround(qp.ssm_mib * MiB));
            lc.state_bytes = CASCADE_SSM_LAYER_BYTES;
            lc.kv_per_tok = 0;
        } else if (k == 'A') {
            lc.weight_bytes = uint64_t(std::llround(qp.attn_mib * MiB));
            lc.state_bytes = 0;
            lc.kv_per_tok = cascade_kv_per_tok(kv_type);
        } else {
            lc.weight_bytes = uint64_t(std::llround(qp.moe_mib * MiB));
            lc.state_bytes = 0;
            lc.kv_per_tok = 0;
        }
        total_weights += lc.weight_bytes;
    }
}

// Realistic Cascade-3-30B-A3B Q4_K_M weight breakdown (~22.83 GiB total):
//   - 23 Mamba-2 SSM layers: ~30 MiB each
//   -  6 Attention layers:   ~24 MiB each
//   - 23 128-expert MoE layers: ~962 MiB each (slight per-layer variation like real Q4_K_M)
//   - token_embd.weight: ~201 MiB (Q4_K / Q5_0)
//   - output.weight + output_norm.weight: ~290 MiB (Q6_K)
static void make_q4km_profile(std::vector<CascadeLayerCost> &layers, uint64_t &embed_b, uint64_t &head_b,
                              uint64_t &total_weights) {
    layers.resize(CASCADE_N_LAYER);
    constexpr uint64_t MiB = 1ull << 20;
    embed_b = 201 * MiB;
    head_b = 290 * MiB;
    total_weights = embed_b + head_b;
    for (int i = 0; i < CASCADE_N_LAYER; ++i) {
        const char k = CASCADE_LAYER_PATTERN[i];
        auto &lc = layers[i];
        lc.kind = k;
        if (k == 'S') {
            lc.weight_bytes = 30 * MiB + uint64_t(i % 3) * (MiB / 2);
            lc.state_bytes = CASCADE_SSM_LAYER_BYTES;
            lc.kv_per_tok = 0;
        } else if (k == 'A') {
            lc.weight_bytes = 24 * MiB;
            lc.state_bytes = 0;
            lc.kv_per_tok = CASCADE_ATTN_KV_PER_TOK;
        } else {
            lc.weight_bytes = 962 * MiB + uint64_t(i % 5) * (2 * MiB);
            lc.state_bytes = 0;
            lc.kv_per_tok = 0;
        }
        total_weights += lc.weight_bytes;
    }
}

static void check_conservation(const CascadeSplitPlan &plan, uint64_t total_weights, bool spec_buffers = true) {
    uint64_t sum_w = 0, sum_st = 0, sum_bak = 0, sum_kv = 0, sum_win = 0;
    int sum_ssm = 0, sum_attn = 0, sum_moe = 0;
    int prev_hi = 0;
    const int S = int(plan.stages.size());
    CHECK(S == int(plan.devs.size()));
    CHECK(int(plan.cuts.size()) == (S > 1 ? S - 1 : 0));
    const uint64_t exp_kv_per_attn = cascade_kv_per_tok(plan.kv_type);
    const uint64_t exp_win_per_attn = cascade_kv_window_bytes(plan.kv_type);

    for (int s = 0; s < S; ++s) {
        const auto &st = plan.stages[s];
        CHECK(st.stage == s);
        CHECK(st.dev == plan.devs[s]);
        CHECK(st.lo == prev_hi);
        CHECK(st.lo < st.hi);
        CHECK(st.has_embed == (s == 0));
        CHECK(st.has_head == (s == S - 1));
        CHECK(st.host_embed == (s == 0 && plan.host_embd));
        CHECK(st.host_state_bak == (spec_buffers && plan.host_state_bak));
        CHECK(st.state_bytes == uint64_t(st.n_ssm) * CASCADE_SSM_LAYER_BYTES);
        CHECK(st.state_bak_bytes == ((spec_buffers && !plan.host_state_bak) ? st.state_bytes : 0));
        CHECK(st.kv_per_tok == uint64_t(st.n_attn) * exp_kv_per_attn);
        CHECK(st.kv_window_bytes == uint64_t(st.n_attn) * exp_win_per_attn);
        if (s > 0)
            CHECK(plan.cuts[s - 1] == st.lo);
        prev_hi = st.hi;
        sum_w += st.weights;
        sum_st += st.state_bytes;
        sum_bak += st.state_bak_bytes;
        sum_kv += st.kv_per_tok;
        sum_win += st.kv_window_bytes;
        sum_ssm += st.n_ssm;
        sum_attn += st.n_attn;
        sum_moe += st.n_moe;
    }
    CHECK(prev_hi == CASCADE_N_LAYER);
    CHECK(sum_w == total_weights);
    CHECK(sum_ssm == CASCADE_N_SSM);
    CHECK(sum_attn == CASCADE_N_ATTN);
    CHECK(sum_moe == CASCADE_N_MOE);
    CHECK(sum_st == uint64_t(CASCADE_N_SSM) * CASCADE_SSM_LAYER_BYTES);
    CHECK(sum_bak == ((spec_buffers && !plan.host_state_bak) ? sum_st : 0));
    CHECK(sum_kv == uint64_t(CASCADE_N_ATTN) * exp_kv_per_attn);
    CHECK(sum_win == uint64_t(CASCADE_N_ATTN) * exp_win_per_attn);
}

static void test_geometry_and_pattern() {
    CHECK(std::strlen(CASCADE_LAYER_PATTERN) == size_t(CASCADE_N_LAYER));
    int n_s = 0, n_a = 0, n_e = 0;
    for (int i = 0; i < CASCADE_N_LAYER; ++i) {
        if (CASCADE_LAYER_PATTERN[i] == 'S')
            ++n_s;
        else if (CASCADE_LAYER_PATTERN[i] == 'A')
            ++n_a;
        else if (CASCADE_LAYER_PATTERN[i] == 'E')
            ++n_e;
        else
            CHECK(false);
    }
    CHECK(n_s == 23);
    CHECK(n_a == 6);
    CHECK(n_e == 23);
    CHECK(CASCADE_SSM_RECURRENT_FLOATS == 542720ull);
    CHECK(CASCADE_SSM_LAYER_BYTES == 2170880ull);
    CHECK(uint64_t(CASCADE_N_SSM) * CASCADE_SSM_LAYER_BYTES == 49930240ull);
    CHECK(CASCADE_ATTN_KV_PER_TOK == 1024ull);
    CHECK(uint64_t(CASCADE_N_ATTN) * CASCADE_ATTN_KV_PER_TOK == 6144ull);
    CHECK(CASCADE_VERIFY_LOGITS_BYTES == (8ull << 20));
}

static void test_single_card_passthrough() {
    std::vector<CascadeLayerCost> layers;
    uint64_t embed_b = 0, head_b = 0, total_w = 0;
    make_q4km_profile(layers, embed_b, head_b, total_w);

    constexpr uint64_t GiB = 1ull << 30;
    // 32 GiB MI50 fits single card comfortably.
    {
        auto plan = plan_cascade_split({0}, {}, layers, embed_b, head_b, {31 * GiB}, {32 * GiB});
        check_conservation(plan, total_w);
        CHECK(plan.fits);
        CHECK(plan.cuts.empty());
        CHECK(plan.max_ctx >= 262144);
        CHECK(plan.stages[0].scratch == CASCADE_SCRATCH_BYTES + CASCADE_VERIFY_LOGITS_BYTES);
    }
    // Single 16 GiB MI25 cannot fit ~22.83 GiB Q4_K_M.
    {
        auto plan = plan_cascade_split({0}, {}, layers, embed_b, head_b, {15800ull << 20}, {16 * GiB});
        check_conservation(plan, total_w);
        CHECK(!plan.fits);
        CHECK(plan.max_ctx == 0);
    }
    // Single card rejects explicit cuts.
    CHECK(throws_ex<std::invalid_argument>([&] {
        plan_cascade_split({0}, {26}, layers, embed_b, head_b, {32 * GiB}, {32 * GiB});
    }));
}

static void test_dual_mi25_balanced() {
    std::vector<CascadeLayerCost> layers;
    uint64_t embed_b = 0, head_b = 0, total_w = 0;
    make_q4km_profile(layers, embed_b, head_b, total_w);

    constexpr uint64_t GiB = 1ull << 30;
    const uint64_t mi25_free = 15800ull << 20;
    const uint64_t mi25_total = 16 * GiB;

    auto plan = plan_cascade_split({0, 1}, {}, layers, embed_b, head_b, {mi25_free, mi25_free},
                                   {mi25_total, mi25_total});
    check_conservation(plan, total_w);
    CHECK(plan.fits);
    CHECK(!plan.explicit_cuts);
    CHECK(plan.cuts.size() == 1);
    // Both MI25s should sit around ~11.4-12.0 GiB weights, balanced within ~1 MoE layer (~1.1 GiB).
    const uint64_t w0 = plan.stages[0].weights;
    const uint64_t w1 = plan.stages[1].weights;
    const uint64_t diff = w0 > w1 ? w0 - w1 : w1 - w0;
    CHECK(diff <= (1100ull << 20));
    CHECK(plan.stages[0].fixed_bytes() < mi25_free);
    CHECK(plan.stages[1].fixed_bytes() < mi25_free);
    // Generous context room (> 256K tokens!) on 2x 16 GiB MI25.
    CHECK(plan.max_ctx >= 262144);
    CHECK(plan.stages[0].n_attn >= 2 && plan.stages[1].n_attn >= 2);
    CHECK(plan.stages[0].n_ssm >= 9 && plan.stages[1].n_ssm >= 9);

    // Offline weight-balance mode (no GPU free bytes passed).
    auto offline = plan_cascade_split({0, 1}, {}, layers, embed_b, head_b, {}, {});
    check_conservation(offline, total_w);
    CHECK(offline.fits);
    const uint64_t ow0 = offline.stages[0].weights;
    const uint64_t ow1 = offline.stages[1].weights;
    CHECK((ow0 > ow1 ? ow0 - ow1 : ow1 - ow0) <= (1100ull << 20));
}

static void test_3_4_8_card_splits() {
    std::vector<CascadeLayerCost> layers;
    uint64_t embed_b = 0, head_b = 0, total_w = 0;
    make_q4km_profile(layers, embed_b, head_b, total_w);

    constexpr uint64_t GiB = 1ull << 30;
    const uint64_t mi25_free = 15800ull << 20;

    // 3 cards
    {
        auto plan = plan_cascade_split({0, 1, 2}, {}, layers, embed_b, head_b,
                                       {mi25_free, mi25_free, mi25_free}, {16 * GiB, 16 * GiB, 16 * GiB});
        check_conservation(plan, total_w);
        CHECK(plan.fits);
        CHECK(plan.cuts.size() == 2);
        CHECK(plan.cuts[0] < plan.cuts[1]);
        uint64_t min_w = plan.stages[0].weights, max_w = min_w;
        for (const auto &st : plan.stages) {
            min_w = std::min(min_w, st.weights);
            max_w = std::max(max_w, st.weights);
        }
        // Pass 3 variance minimization ensures all 3 stages are balanced within ~1.2 GiB.
        CHECK(max_w - min_w <= (1200ull << 20));
    }

    // 4 cards
    {
        auto plan = plan_cascade_split({0, 1, 2, 3}, {}, layers, embed_b, head_b,
                                       {mi25_free, mi25_free, mi25_free, mi25_free},
                                       {16 * GiB, 16 * GiB, 16 * GiB, 16 * GiB});
        check_conservation(plan, total_w);
        CHECK(plan.fits);
        CHECK(plan.cuts.size() == 3);
        uint64_t min_w = plan.stages[0].weights, max_w = min_w;
        for (const auto &st : plan.stages) {
            min_w = std::min(min_w, st.weights);
            max_w = std::max(max_w, st.weights);
        }
        CHECK(max_w - min_w <= (1300ull << 20));
    }

    // 8 cards (8 GiB each)
    {
        std::vector<int> devs = {0, 1, 2, 3, 4, 5, 6, 7};
        std::vector<uint64_t> fr(8, 8 * GiB), tot(8, 8 * GiB);
        auto plan = plan_cascade_split(devs, {}, layers, embed_b, head_b, fr, tot);
        check_conservation(plan, total_w);
        CHECK(plan.fits);
        CHECK(plan.cuts.size() == 7);
    }
}

static void test_heterogeneous_vram_and_dup_devs() {
    std::vector<CascadeLayerCost> layers;
    uint64_t embed_b = 0, head_b = 0, total_w = 0;
    make_q4km_profile(layers, embed_b, head_b, total_w);

    constexpr uint64_t GiB = 1ull << 30;

    // 9 GiB card + 24 GiB card: balanced 50/50 (~11.4 GiB) would OOM on card 0!
    // DP must assign far fewer layers to card 0 and more to card 1 so BOTH fit.
    {
        auto plan = plan_cascade_split({0, 1}, {}, layers, embed_b, head_b, {9 * GiB, 24 * GiB}, {10 * GiB, 24 * GiB});
        check_conservation(plan, total_w);
        CHECK(plan.fits);
        CHECK(plan.stages[0].weights < 8 * GiB);
        CHECK(plan.stages[1].weights > 14 * GiB);
        CHECK(plan.stages[0].fixed_bytes() < 9 * GiB);
        CHECK(plan.stages[1].fixed_bytes() < 24 * GiB);
        CHECK(plan.max_ctx >= 65536);
    }

    // 3 heterogeneous cards: 8 GiB + 16 GiB + 24 GiB.
    {
        auto plan = plan_cascade_split({0, 1, 2}, {}, layers, embed_b, head_b, {8 * GiB, 16 * GiB, 24 * GiB},
                                       {8 * GiB, 16 * GiB, 24 * GiB});
        check_conservation(plan, total_w);
        CHECK(plan.fits);
        CHECK(plan.stages[0].weights < plan.stages[1].weights);
        CHECK(plan.stages[1].weights < plan.stages[2].weights);
    }

    // Insufficient combined VRAM: 2 x 8 GiB cannot hold 22.83 GiB.
    {
        auto plan = plan_cascade_split({0, 1}, {}, layers, embed_b, head_b, {8 * GiB, 8 * GiB}, {8 * GiB, 8 * GiB});
        check_conservation(plan, total_w);
        CHECK(!plan.fits);
        CHECK(plan.max_ctx == 0);
    }

    // Duplicate device (G9_ALLOW_DUP_DEVS=1): 2 stages sharing one 32 GiB card -> 15.8 GiB/stage.
    {
        auto plan = plan_cascade_split({0, 0}, {}, layers, embed_b, head_b, {31600ull << 20, 31600ull << 20},
                                       {32 * GiB, 32 * GiB});
        check_conservation(plan, total_w);
        CHECK(plan.fits);
        CHECK(plan.stages[0].free_bytes == (15800ull << 20));
        CHECK(plan.stages[1].free_bytes == (15800ull << 20));
    }

    // want_ctx constraint test.
    {
        CascadePlanOpts opts;
        opts.want_ctx = 16384;
        auto plan = plan_cascade_split({0, 1}, {}, layers, embed_b, head_b, {15800ull << 20, 15800ull << 20},
                                       {16 * GiB, 16 * GiB}, opts);
        check_conservation(plan, total_w);
        CHECK(plan.fits);
        CHECK(plan.stages[0].need_bytes(16384) <= plan.stages[0].free_bytes);
        CHECK(plan.stages[1].need_bytes(16384) <= plan.stages[1].free_bytes);
    }
}

static void test_explicit_cuts_and_parse_split() {
    std::vector<CascadeLayerCost> layers;
    uint64_t embed_b = 0, head_b = 0, total_w = 0;
    make_q4km_profile(layers, embed_b, head_b, total_w);

    constexpr uint64_t GiB = 1ull << 30;
    // Explicit cut via parse_pipeline_spec("0,1:26", 2).
    {
        SplitSpec sp = parse_pipeline_spec("0,1:26", 2);
        CHECK(sp.devs == (std::vector<int>{0, 1}));
        CHECK(sp.cuts == (std::vector<int>{26}));
        auto plan = plan_cascade_split(sp.devs, sp.cuts, layers, embed_b, head_b, {16 * GiB, 16 * GiB},
                                       {16 * GiB, 16 * GiB});
        check_conservation(plan, total_w);
        CHECK(plan.explicit_cuts);
        CHECK(plan.stages[0].lo == 0 && plan.stages[0].hi == 26);
        CHECK(plan.stages[1].lo == 26 && plan.stages[1].hi == 52);
        CHECK(plan.fits);
    }

    // Explicit cut leaving 0 attention layers on stage 1 (layers [43, 52) are all S/E):
    // must not divide by zero in cascade_stage_max_ctx!
    {
        auto plan = plan_cascade_split({0, 1}, {43}, layers, embed_b, head_b, {32 * GiB, 32 * GiB},
                                       {32 * GiB, 32 * GiB});
        check_conservation(plan, total_w);
        CHECK(plan.stages[0].n_attn == 6);
        CHECK(plan.stages[1].n_attn == 0);
        CHECK(plan.stages[1].kv_per_tok == 0);
        CHECK(plan.stages[1].max_ctx == 1048576);
        CHECK(plan.fits);
    }

    // Invalid explicit cuts rejected.
    CHECK(throws_ex<std::invalid_argument>([&] {
        plan_cascade_split({0, 1}, {0}, layers, embed_b, head_b, {}, {});
    }));
    CHECK(throws_ex<std::invalid_argument>([&] {
        plan_cascade_split({0, 1}, {52}, layers, embed_b, head_b, {}, {});
    }));
    CHECK(throws_ex<std::invalid_argument>([&] {
        plan_cascade_split({0, 1, 2}, {26}, layers, embed_b, head_b, {}, {});
    }));
    CHECK(throws_ex<std::invalid_argument>([&] {
        plan_cascade_split({0, 1, 2}, {30, 20}, layers, embed_b, head_b, {}, {});
    }));
    CHECK(throws_ex<std::invalid_argument>([&] {
        plan_cascade_split({0, 1, 2}, {20, 20}, layers, embed_b, head_b, {}, {});
    }));
}

static void test_spec_state_tracking() {
    CascadeSpecState st(/*cap=*/256, /*smax=*/16, /*voc=*/CASCADE_N_VOCAB);
    CHECK(st.n_past() == 0);
    CHECK(!st.has_pending());

    // Prefill 10 tokens.
    std::vector<int32_t> init = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    st.push_history(init.data(), int(init.size()));
    CHECK(st.n_past() == 10);

    // 1. Full accept (K = 4, n_accept = 4): no snapshot restore, no replay, logits_row = 3.
    int32_t v1[4] = {11, 12, 13, 14};
    st.begin_verify(v1, 4);
    CHECK(st.has_pending());
    CHECK(st.pending_width() == 4);
    CHECK(st.snapshot_valid);
    CHECK(st.snapshot_pos == 10);
    CHECK(st.n_past() == 10); // not committed yet

    // Idle guards while verify is pending.
    CHECK(throws_ex<std::logic_error>([&] { st.ensure_idle("decode"); }));
    CHECK(throws_ex<std::logic_error>([&] { st.begin_verify(v1, 4); }));
    CHECK(throws_ex<std::logic_error>([&] { st.push_history(v1, 1); }));
    CHECK(throws_ex<std::logic_error>([&] { st.resume(init.data(), init.size()); }));

    auto a1 = st.commit_verify(4);
    CHECK(!a1.restore_snapshot);
    CHECK(a1.replay_n == 0);
    CHECK(a1.logits_row == 3);
    CHECK(!st.has_pending());
    CHECK(!st.snapshot_valid);
    CHECK(st.n_past() == 14);
    CHECK(st.rollback_calls == 0);
    CHECK(st.history.back() == 14);

    // 2. Partial accept (K = 6, n_accept = 2): restore snapshot, replay 2 tokens, logits_row = 1.
    int32_t v2[6] = {20, 21, 22, 23, 24, 25};
    st.begin_verify(v2, 6);
    CHECK(st.snapshot_pos == 14);
    auto a2 = st.commit_verify(2);
    CHECK(a2.restore_snapshot);
    CHECK(a2.replay_n == 2);
    CHECK(a2.logits_row == 1);
    CHECK(st.n_past() == 16);
    CHECK(st.history[14] == 20 && st.history[15] == 21);
    CHECK(st.rollback_calls == 1);

    // 3. Zero accept / full rollback (K = 5, n_accept = 0): restore snapshot, replay 0, logits_row = -1.
    int32_t v3[5] = {30, 31, 32, 33, 34};
    st.begin_verify(v3, 5);
    auto a3 = st.commit_verify(0);
    CHECK(a3.restore_snapshot);
    CHECK(a3.replay_n == 0);
    CHECK(a3.logits_row == -1);
    CHECK(st.n_past() == 16); // unchanged!
    CHECK(st.history[15] == 21);
    CHECK(st.rollback_calls == 2);

    // 4. Error handling.
    CHECK(throws_ex<std::logic_error>([&] { st.commit_verify(1); }));
    CHECK(throws_ex<std::invalid_argument>([&] { st.begin_verify(v1, 0); }));
    CHECK(throws_ex<std::invalid_argument>([&] { st.begin_verify(v1, 17); }));
    CHECK(throws_ex<std::invalid_argument>([&] { st.begin_verify(nullptr, 1); }));
    int32_t bad_neg[1] = {-1};
    int32_t bad_hi[1] = {CASCADE_N_VOCAB};
    CHECK(throws_ex<std::out_of_range>([&] { st.begin_verify(bad_neg, 1); }));
    CHECK(throws_ex<std::out_of_range>([&] { st.begin_verify(bad_hi, 1); }));
    st.begin_verify(v1, 3);
    CHECK(throws_ex<std::invalid_argument>([&] { st.commit_verify(-1); }));
    CHECK(throws_ex<std::invalid_argument>([&] { st.commit_verify(4); }));
    // reset() clears pending verify cleanly.
    st.reset();
    CHECK(!st.has_pending());
    CHECK(st.n_past() == 0);

    // 5. Randomized fuzz over 500 verify/commit rounds verifying exact history and capacity invariants.
    CascadeSpecState fuzz(/*cap=*/4096, /*smax=*/16, /*voc=*/CASCADE_N_VOCAB);
    std::vector<int32_t> expected_hist;
    uint32_t rng = 0x13579BDFu;
    auto next_u32 = [&] {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };
    uint64_t expected_verified = 0, expected_accepted = 0, expected_rollbacks = 0;
    for (int step = 0; step < 500; ++step) {
        const int rem = fuzz.capacity - fuzz.n_past();
        if (rem <= 0)
            break;
        const int K = std::min(rem, int(next_u32() % 16) + 1);
        std::vector<int32_t> toks(static_cast<size_t>(K));
        for (int j = 0; j < K; ++j)
            toks[j] = int32_t(next_u32() % uint32_t(CASCADE_N_VOCAB));
        const int n_accept = int(next_u32() % uint32_t(K + 1));

        const size_t before_n = expected_hist.size();
        fuzz.begin_verify(toks.data(), K);
        CHECK(fuzz.snapshot_pos == before_n);
        auto act = fuzz.commit_verify(n_accept);
        CHECK(act.restore_snapshot == (n_accept < K));
        CHECK(act.replay_n == (n_accept < K ? n_accept : 0));
        CHECK(act.logits_row == (n_accept > 0 ? n_accept - 1 : -1));
        for (int j = 0; j < n_accept; ++j)
            expected_hist.push_back(toks[j]);
        expected_verified += uint64_t(K);
        expected_accepted += uint64_t(n_accept);
        if (n_accept < K)
            ++expected_rollbacks;
        CHECK(fuzz.history == expected_hist);
    }
    CHECK(fuzz.tokens_verified == expected_verified);
    CHECK(fuzz.tokens_accepted == expected_accepted);
    CHECK(fuzz.rollback_calls == expected_rollbacks);

    // Capacity overflow check.
    CascadeSpecState tight(/*cap=*/5, /*smax=*/16, /*voc=*/100);
    int32_t five[5] = {1, 2, 3, 4, 5};
    tight.push_history(five, 3);
    CHECK(throws_ex<std::out_of_range>([&] { tight.begin_verify(five, 3); })); // 3 + 3 > 5
    tight.begin_verify(five, 2); // 3 + 2 == 5 fits!
    tight.commit_verify(2);
    CHECK(tight.n_past() == 5);
    CHECK(throws_ex<std::out_of_range>([&] { tight.begin_verify(five, 1); }));
}

struct ScopedEnv {
    std::string name;
    bool had = false;
    std::string old_val;
    explicit ScopedEnv(const char *k) : name(k) {
        const char *v = std::getenv(k);
        if (v) {
            had = true;
            old_val = v;
        }
    }
    void set(const char *v) {
        if (v)
            setenv(name.c_str(), v, 1);
        else
            unsetenv(name.c_str());
    }
    ~ScopedEnv() {
        if (had)
            setenv(name.c_str(), old_val.c_str(), 1);
        else
            unsetenv(name.c_str());
    }
};

static void test_host_embd_and_quant_profiles() {
    constexpr uint64_t MiB = 1ull << 20;
    constexpr uint64_t GiB = 1ull << 30;
    const uint64_t mi25_free = 15800ull * MiB; // typical ROCm 6.3.4 free HBM2 on 16 GiB MI25
    const uint64_t mi25_tot = 16ull * GiB;

    // Exact Nemotron-Cascade-3 30B-A3B GGUF quant profiles (31.57B params: 23S / 6A / 23E + embd + head):
    //   Q4_K_M:     22.83 GiB raw -> 22.61 GiB GPU (embed Q5_0 = 231.0 MiB)
    //   Q6_K:       24.13 GiB raw -> 23.86 GiB GPU (embed Q6_K = 275.625 MiB)
    //   UD-Q6_K_XL: 28.00 GiB raw -> 27.73 GiB GPU (embed Q6_K = 275.625 MiB)
    //   Q8_0:       31.27 GiB raw -> 30.92 GiB GPU (embed Q8_0 = 357.0 MiB)
    const QuantProfile profiles[4] = {
        {"Q4_K_M", 231.0, 275.625, 30.5, 19.0, 959.0},
        {"Q6_K", 275.625, 275.625, 30.5, 18.4, 1015.0},
        {"UD-Q6_K_XL", 275.625, 275.625, 39.4, 23.7, 1177.0},
        {"Q8_0", 357.0, 357.0, 39.37, 23.72, 1315.73},
    };

    printf("\n--- Cascade-3 30B-A3B 2x 16 GiB MI25 VRAM & max_ctx Projections ---\n");
    for (const auto &qp : profiles) {
        std::vector<CascadeLayerCost> layers;
        uint64_t embed_b = 0, head_b = 0, total_w = 0;
        make_quant_profile(qp, layers, embed_b, head_b, total_w, CascadeKvType::F16);

        // 1. Baseline: VRAM embed, F16 KV, VRAM state_bak, 512 MiB reserve, 56 MiB scratch.
        CascadePlanOpts base_opts;
        base_opts.host_embd = false;
        base_opts.host_state_bak = false;
        base_opts.kv_type = CascadeKvType::F16;
        base_opts.reserve_bytes = CASCADE_RESERVE_BYTES;
        base_opts.scratch_bytes = CASCADE_SCRATCH_BYTES;
        auto base = plan_cascade_split({0, 1}, {}, layers, embed_b, head_b, {mi25_free, mi25_free},
                                       {mi25_tot, mi25_tot}, base_opts);
        check_conservation(base, total_w);

        // 2. Host embed only (default G9_CASCADE_HOST_EMBD=1): 0 VRAM embed!
        CascadePlanOpts he_opts = base_opts;
        he_opts.host_embd = true;
        auto he = plan_cascade_split({0, 1}, {}, layers, embed_b, head_b, {mi25_free, mi25_free},
                                     {mi25_tot, mi25_tot}, he_opts);
        check_conservation(he, total_w - embed_b);
        CHECK(he.host_embd);
        CHECK(he.stages[0].host_embed);
        CHECK(!he.stages[1].host_embed);
        CHECK(he.stages[0].weights + he.stages[1].weights == total_w - embed_b);

        // Total fixed VRAM across both cards drops by the exact embed_b!
        const uint64_t base_sum_fixed = base.stages[0].fixed_bytes() + base.stages[1].fixed_bytes();
        const uint64_t he_sum_fixed = he.stages[0].fixed_bytes() + he.stages[1].fixed_bytes();
        CHECK(base_sum_fixed - he_sum_fixed == embed_b);
        CHECK(he.max_ctx >= base.max_ctx);

        // 3. Full Track E tight mode: host_embd=1 + G9_KV=rotor4 + G9_VRAM_TIGHT=1
        //    (host_bak=1, reserve=160 MiB, chunk=64 -> 32 MiB scratch).
        CascadePlanOpts tight_opts;
        tight_opts.host_embd = true;
        tight_opts.host_state_bak = true;
        tight_opts.kv_type = CascadeKvType::ROTOR4;
        tight_opts.eff_chunk = CASCADE_TIGHT_CHUNK;
        tight_opts.scratch_bytes = cascade_scratch_bytes(CASCADE_TIGHT_CHUNK);
        tight_opts.reserve_bytes = CASCADE_TIGHT_RESERVE_BYTES;
        auto tight = plan_cascade_split({0, 1}, {}, layers, embed_b, head_b, {mi25_free, mi25_free},
                                        {mi25_tot, mi25_tot}, tight_opts);
        check_conservation(tight, total_w - embed_b);

        const uint64_t base_max_fixed = std::max(base.stages[0].fixed_bytes(), base.stages[1].fixed_bytes());
        const uint64_t tight_max_fixed = std::max(tight.stages[0].fixed_bytes(), tight.stages[1].fixed_bytes());
        const uint64_t tight_sum_fixed = tight.stages[0].fixed_bytes() + tight.stages[1].fixed_bytes();
        // Total fixed VRAM saved across 2 cards >= 1,030 MiB (515+ MiB/card average before KV!);
        // at 128K ctx, rotor4 saves another 552 MiB (276 MiB/card) -> 790-854 MiB/card reclaimed!
        const uint64_t base_128k_sum = base.stages[0].need_bytes(131072) + base.stages[1].need_bytes(131072);
        const uint64_t tight_128k_sum = tight.stages[0].need_bytes(131072) + tight.stages[1].need_bytes(131072);
        const uint64_t avg_saved_128k = (base_128k_sum - tight_128k_sum) / 2u;
        CHECK(base_sum_fixed - tight_sum_fixed >= 1024ull * MiB);
        CHECK(avg_saved_128k >= 790ull * MiB);

        printf("  %-10s raw=%.2f GiB gpu_w=%.2f GiB | base: cut=%2d max_fixed=%5.0f MiB ctx=%7d (fit=%d)"
               " | tight+rotor4: cut=%2d max_fixed=%5.0f MiB ctx=%7d (fit=%d) | saved@128K=%.0f MiB/card\n",
               qp.name, double(total_w) / double(GiB), double(total_w - embed_b) / double(GiB),
               base.cuts[0], double(base_max_fixed) / double(MiB), base.max_ctx, base.fits ? 1 : 0,
               tight.cuts[0], double(tight_max_fixed) / double(MiB), tight.max_ctx, tight.fits ? 1 : 0,
               double(avg_saved_128k) / double(MiB));

        if (std::strcmp(qp.name, "Q4_K_M") == 0 || std::strcmp(qp.name, "Q6_K") == 0) {
            CHECK(tight.fits);
            CHECK(tight.max_ctx == 1048576); // 1M context in 100% VRAM!
        } else if (std::strcmp(qp.name, "UD-Q6_K_XL") == 0) {
            CHECK(tight.fits);
            CHECK(tight.max_ctx == 1048576); // 1M context in 100% VRAM with G9_VRAM_TIGHT=1 + G9_KV=rotor4!
            // Even with default 512 MiB reserve + host_embd + rotor4, UD-Q6_K_XL jumps from ~144K -> ~513K (> 3.5x)!
            CascadePlanOpts norm_r4 = he_opts;
            norm_r4.kv_type = CascadeKvType::ROTOR4;
            auto nr4 = plan_cascade_split({0, 1}, {}, layers, embed_b, head_b, {mi25_free, mi25_free},
                                          {mi25_tot, mi25_tot}, norm_r4);
            CHECK(nr4.fits);
            CHECK(nr4.max_ctx >= 491520);
            CHECK(nr4.max_ctx >= base.max_ctx * 3);
        } else if (std::strcmp(qp.name, "Q8_0") == 0) {
            // Pure Q8_0 (31.27 GiB raw -> 30.92 GiB GPU): 23 MoE layers split 12/11 puts 12 MoE (15.97 GiB weights)
            // on Stage 0 without embed. Track E reclaims > 1,150 MiB total (> 630 MiB on bottleneck Stage 0, and
            // > 850 MiB/card at 128K ctx), pushing Q8_0 to the exact physical 2x 16 GiB boundary!
            CHECK(!base.fits);
            CHECK(base_sum_fixed - tight_sum_fixed >= 1150ull * MiB);
            CHECK(base_max_fixed - tight_max_fixed >= 630ull * MiB);
            CHECK(avg_saved_128k >= 850ull * MiB);
            // With 16.5 GiB/card free (or 3x 16 GiB MI25), tight+rotor4 Q8_0 fits with generous context while
            // baseline still OOMs on 2x 16.5 GiB!
            const uint64_t tight_2x = 16896ull * MiB; // 16.5 GiB/card
            auto base_165 = plan_cascade_split({0, 1}, {}, layers, embed_b, head_b, {tight_2x, tight_2x},
                                               {tight_2x, tight_2x}, base_opts);
            auto tight_165 = plan_cascade_split({0, 1}, {}, layers, embed_b, head_b, {tight_2x, tight_2x},
                                                {tight_2x, tight_2x}, tight_opts);
            CHECK(!base_165.fits);
            CHECK(tight_165.fits);
            CHECK(tight_165.max_ctx >= 262144);
        }
    }
}

static void test_lowbit_kv_sizing_and_scaling() {
    // Exact byte sizing for D=128, n_kvh=2, n_attn=6.
    CHECK(cascade_kv_row_bytes(CascadeKvType::F16) == 256u);
    CHECK(cascade_kv_row_bytes(CascadeKvType::Q8_0) == 136u);
    CHECK(cascade_kv_row_bytes(CascadeKvType::ROTOR4) == 72u);

    CHECK(cascade_kv_per_tok(CascadeKvType::F16) == 1024u);
    CHECK(cascade_kv_per_tok(CascadeKvType::Q8_0) == 544u);
    CHECK(cascade_kv_per_tok(CascadeKvType::ROTOR4) == 288u);

    CHECK(CASCADE_N_ATTN * cascade_kv_per_tok(CascadeKvType::F16) == 6144u);
    CHECK(CASCADE_N_ATTN * cascade_kv_per_tok(CascadeKvType::Q8_0) == 3264u);
    CHECK(CASCADE_N_ATTN * cascade_kv_per_tok(CascadeKvType::ROTOR4) == 1728u);

    // Compression ratios: 3.556x for rotor4, 1.882x for q8_0.
    const double r4_ratio = double(cascade_kv_per_tok(CascadeKvType::F16)) /
                            double(cascade_kv_per_tok(CascadeKvType::ROTOR4));
    const double q8_ratio = double(cascade_kv_per_tok(CascadeKvType::F16)) /
                            double(cascade_kv_per_tok(CascadeKvType::Q8_0));
    CHECK(std::fabs(r4_ratio - (1024.0 / 288.0)) < 1e-12);
    CHECK(r4_ratio > 3.55 && r4_ratio < 3.56);
    CHECK(std::fabs(q8_ratio - (1024.0 / 544.0)) < 1e-12);
    CHECK(q8_ratio > 1.88 && q8_ratio < 1.89);

    // FP16 sink (8) + ring (96) = 104 rows -> 53,248 B per half, 106,496 B (104 KiB) per attn layer.
    CHECK(CASCADE_KV_SINK == 8);
    CHECK(CASCADE_KV_RECENT == 64);
    CHECK(CASCADE_KV_RING == 96);
    CHECK(CASCADE_KV_RING >= CASCADE_KV_RECENT + CASCADE_SPEC_MAX); // spec rollback slack
    CHECK(CASCADE_KV_SUBBATCH <= CASCADE_KV_RING - CASCADE_KV_RECENT);
    CHECK(cascade_kv_win_half_bytes() == 53248u);
    CHECK(cascade_kv_window_bytes(CascadeKvType::F16) == 0u);
    CHECK(cascade_kv_window_bytes(CascadeKvType::Q8_0) == 106496u);
    CHECK(cascade_kv_window_bytes(CascadeKvType::ROTOR4) == 106496u);

    // Alignment of layer allocations (exact at 256-aligned ctx, padded cleanly at odd ctx).
    CHECK(cascade_kv_layer_alloc_bytes(CascadeKvType::F16, 131072) == 131072ull * 1024ull);
    CHECK(cascade_kv_layer_alloc_bytes(CascadeKvType::ROTOR4, 131072) == 131072ull * 288ull + 106496ull);
    CHECK(cascade_kv_layer_alloc_bytes(CascadeKvType::Q8_0, 131072) == 131072ull * 544ull + 106496ull);
    CHECK(cascade_kv_layer_alloc_bytes(CascadeKvType::ROTOR4, 1000) >= 1000ull * 288ull + 106496ull);
    CHECK(cascade_kv_layer_alloc_bytes(CascadeKvType::ROTOR4, 1000) % 256u == 0u);

    // KV parser validation.
    CHECK(cascade_parse_kv("") == CascadeKvType::F16);
    CHECK(cascade_parse_kv("f16") == CascadeKvType::F16);
    CHECK(cascade_parse_kv("q8_0") == CascadeKvType::Q8_0);
    CHECK(cascade_parse_kv("rotor4") == CascadeKvType::ROTOR4);
    CHECK(std::strcmp(cascade_kv_name(CascadeKvType::F16), "f16") == 0);
    CHECK(std::strcmp(cascade_kv_name(CascadeKvType::Q8_0), "q8_0") == 0);
    CHECK(std::strcmp(cascade_kv_name(CascadeKvType::ROTOR4), "rotor4") == 0);
    CHECK(throws_ex<std::runtime_error>([] { (void)cascade_parse_kv("q4_0"); }));
    CHECK(throws_ex<std::runtime_error>([] { (void)cascade_parse_kv("fp8"); }));

    // Verify uncapped max_ctx scales by ~3.55x (rotor4) and ~1.88x (q8_0) on identical free VRAM!
    std::vector<CascadeLayerCost> layers;
    uint64_t embed_b = 0, head_b = 0, total_w = 0;
    make_q4km_profile(layers, embed_b, head_b, total_w);

    constexpr uint64_t GiB = 1ull << 30;
    const uint64_t free_b = 15800ull << 20;
    CascadePlanOpts o_f16;
    o_f16.ctx_cap = 1 << 22; // 4M uncapped to observe pure scaling ratio
    o_f16.host_embd = true;
    o_f16.kv_type = CascadeKvType::F16;

    CascadePlanOpts o_q8 = o_f16;
    o_q8.kv_type = CascadeKvType::Q8_0;

    CascadePlanOpts o_r4 = o_f16;
    o_r4.kv_type = CascadeKvType::ROTOR4;

    // Use explicit symmetric cut 26 (3 attn layers on stage 0, 3 attn layers on stage 1) for exact apples-to-apples check.
    auto pf16 = plan_cascade_split({0, 1}, {26}, layers, embed_b, head_b, {free_b, free_b}, {16 * GiB, 16 * GiB}, o_f16);
    auto pq8 = plan_cascade_split({0, 1}, {26}, layers, embed_b, head_b, {free_b, free_b}, {16 * GiB, 16 * GiB}, o_q8);
    auto pr4 = plan_cascade_split({0, 1}, {26}, layers, embed_b, head_b, {free_b, free_b}, {16 * GiB, 16 * GiB}, o_r4);

    check_conservation(pf16, total_w - embed_b);
    check_conservation(pq8, total_w - embed_b);
    check_conservation(pr4, total_w - embed_b);

    CHECK(pf16.stages[0].kv_window_bytes == 0u);
    CHECK(pq8.stages[0].kv_window_bytes == uint64_t(pq8.stages[0].n_attn) * 106496u);
    CHECK(pr4.stages[0].kv_window_bytes == uint64_t(pr4.stages[0].n_attn) * 106496u);

    const double q8_ctx_gain = double(pq8.max_ctx) / double(pf16.max_ctx);
    const double r4_ctx_gain = double(pr4.max_ctx) / double(pf16.max_ctx);
    CHECK(q8_ctx_gain > 1.87 && q8_ctx_gain < 1.89);
    CHECK(r4_ctx_gain > 3.54 && r4_ctx_gain < 3.57);
}

static void test_env_tight_reserve_and_host_bak() {
    ScopedEnv e_tight("G9_VRAM_TIGHT");
    ScopedEnv e_embd("G9_CASCADE_HOST_EMBD");
    ScopedEnv e_bak("G9_CASCADE_HOST_BAK");
    ScopedEnv e_res("G9_CASCADE_RESERVE_MB");
    ScopedEnv e_chk("G9_CASCADE_CHUNK");
    ScopedEnv e_kv("G9_KV");

    // 1. Clean defaults (all unset).
    e_tight.set(nullptr);
    e_embd.set(nullptr);
    e_bak.set(nullptr);
    e_res.set(nullptr);
    e_chk.set(nullptr);
    e_kv.set(nullptr);
    {
        auto opts = cascade_plan_opts_from_env();
        CHECK(opts.host_embd == true);
        CHECK(opts.host_state_bak == false);
        CHECK(opts.reserve_bytes == (512ull << 20));
        CHECK(opts.eff_chunk == 128);
        CHECK(opts.scratch_bytes == (56ull << 20));
        CHECK(opts.kv_type == CascadeKvType::F16);
    }

    // 2. G9_VRAM_TIGHT=1 auto-enables host_bak, 160 MiB reserve, chunk=64 (32 MiB scratch).
    e_tight.set("1");
    {
        auto opts = cascade_plan_opts_from_env();
        CHECK(opts.host_embd == true);
        CHECK(opts.host_state_bak == true);
        CHECK(opts.reserve_bytes == (160ull << 20));
        CHECK(opts.eff_chunk == 64);
        CHECK(opts.scratch_bytes == (32ull << 20));
        CHECK(opts.scratch_bytes >= cascade_scratch_min_bytes(64));
    }

    // 3. Explicit overrides win over G9_VRAM_TIGHT=1.
    e_embd.set("0");
    e_bak.set("0");
    e_res.set("96");
    e_chk.set("32");
    e_kv.set("rotor4");
    {
        auto opts = cascade_plan_opts_from_env();
        CHECK(opts.host_embd == false);
        CHECK(opts.host_state_bak == false);
        CHECK(opts.reserve_bytes == (96ull << 20));
        CHECK(opts.eff_chunk == 32);
        CHECK(opts.scratch_bytes == (26ull << 20));
        CHECK(opts.scratch_bytes >= cascade_scratch_min_bytes(32));
        CHECK(opts.kv_type == CascadeKvType::ROTOR4);
    }

    // 4. Chunk clamping to [CASCADE_SPEC_MAX=16, CASCADE_CHUNK=128].
    e_chk.set("4");
    CHECK(cascade_chunk_env() == 16);
    CHECK(cascade_scratch_bytes(16) == (22ull << 20));
    CHECK(cascade_scratch_bytes(16) >= cascade_scratch_min_bytes(16));
    e_chk.set("512");
    CHECK(cascade_chunk_env() == 128);
    CHECK(cascade_scratch_bytes(128) == (56ull << 20));

    // 5. Planner state_bak VRAM reduction (~25 MiB/card).
    std::vector<CascadeLayerCost> layers;
    uint64_t embed_b = 0, head_b = 0, total_w = 0;
    make_q4km_profile(layers, embed_b, head_b, total_w);
    constexpr uint64_t GiB = 1ull << 30;
    CascadePlanOpts o_vram_bak, o_host_bak;
    o_vram_bak.host_embd = true;
    o_vram_bak.host_state_bak = false;
    o_host_bak.host_embd = true;
    o_host_bak.host_state_bak = true;
    auto p0 = plan_cascade_split({0, 1}, {26}, layers, embed_b, head_b, {15800ull << 20, 15800ull << 20},
                                 {16 * GiB, 16 * GiB}, o_vram_bak);
    auto p1 = plan_cascade_split({0, 1}, {26}, layers, embed_b, head_b, {15800ull << 20, 15800ull << 20},
                                 {16 * GiB, 16 * GiB}, o_host_bak);
    check_conservation(p0, total_w - embed_b);
    check_conservation(p1, total_w - embed_b);
    CHECK(p0.stages[0].state_bak_bytes == uint64_t(p0.stages[0].n_ssm) * CASCADE_SSM_LAYER_BYTES);
    CHECK(p1.stages[0].state_bak_bytes == 0u);
    CHECK(p1.stages[1].state_bak_bytes == 0u);
    const uint64_t saved0 = p0.stages[0].fixed_bytes() - p1.stages[0].fixed_bytes();
    const uint64_t saved1 = p0.stages[1].fixed_bytes() - p1.stages[1].fixed_bytes();
    CHECK(saved0 == p0.stages[0].state_bytes);
    CHECK(saved1 == p0.stages[1].state_bytes);
    CHECK(saved0 + saved1 == uint64_t(CASCADE_N_SSM) * CASCADE_SSM_LAYER_BYTES);
}

// ---- CPU bit-exact reference mirror of src/kernels/kv_rotor.h + Cascade save_kv_lowbit / attention_lowbit ----
namespace c3_ref {

inline uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline float u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

inline uint16_t f2h(float f) {
    const uint32_t u = f2u(f), sg = (u >> 16) & 0x8000u, a = u & 0x7fffffffu;
    if (a >= 0x7f800000u) return uint16_t(sg | (a > 0x7f800000u ? 0x7e00u : 0x7c00u));
    if (a >= 0x477ff000u) return uint16_t(sg | 0x7c00u);
    if (a < 0x38800000u) return uint16_t(sg | uint32_t(rintf(u2f(a) * 16777216.0f)));
    const uint32_t m = a - 0x38000000u;
    return uint16_t(sg | ((m + 0x0fffu + ((m >> 13) & 1u)) >> 13));
}
inline float h2f(uint16_t h) {
    const uint32_t sg = uint32_t(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 0x3ffu;
    if (e == 0) return u2f(sg | f2u(float(m) * (1.0f / 16777216.0f)));
    return u2f(sg | (e == 31 ? 0x7f800000u : (e + 112u) << 23) | (m << 13));
}

constexpr int P[16][5] = {
    { 7,  1, -1, -7, 10}, { 7,  1, -7,  1, 10}, { 1,  7,  1, -7, 10}, { 1, -7, -1,  7, 10},
    { 1, -7,  1,  7, 10}, { 1,  7, -1,  7, 10}, { 3,  6, -2,  0,  7}, {-1,  7,  7, -1, 10},
    { 2,  0, -9,  6, 11}, {-7, -1,  1, -7, 10}, {-1,  8, -4,  0,  9}, {-7,  1, -7,  1, 10},
    {-9, -2,  0,  6, 11}, {-6, -2, -3,  0,  7}, { 0, -1, -8, -4,  9}, { 2,  2, -8,  7, 11}};
constexpr int Q[16][5] = {
    {-1,  7,  1, -7, 10}, { 0,  2, -9,  6, 11}, { 3,  0, -2,  6,  7}, { 8,  1,  0,  4,  9},
    {-1, -7, -7,  1, 10}, { 6,  9,  2,  0, 11}, {-1,  7, -1,  7, 10}, {-4,  0, -8,  1,  9},
    {-1,  7, -7, -1, 10}, {-3, -6,  0,  2,  7}, { 7, -1,  7,  1, 10}, {-2,  8, -7,  2, 11},
    { 1,  7,  1,  7, 10}, {-1,  7,  7, -1, 10}, {-7, -1, -7, -1, 10}, {-1,  7,  7,  1, 10}};

struct RotorTab { float m[16][4][4]; };
constexpr RotorTab make_tab() {
    RotorTab t{};
    for (int r = 0; r < 16; ++r) {
        const int *p = P[r], *q = Q[r];
        const int L[4][4] = {{p[0], -p[1], -p[2], -p[3]}, {p[1], p[0], -p[3], p[2]},
                             {p[2], p[3], p[0], -p[1]}, {p[3], -p[2], p[1], p[0]}};
        const int R[4][4] = {{q[0], -q[1], -q[2], -q[3]}, {q[1], q[0], q[3], -q[2]},
                             {q[2], -q[3], q[0], q[1]}, {q[3], q[2], -q[1], q[0]}};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) {
                int s = 0;
                for (int k = 0; k < 4; ++k) s += L[i][k] * R[k][j];
                t.m[r][i][j] = float(s) / float(p[4] * q[4]);
            }
    }
    return t;
}
inline const RotorTab &tab() { static constexpr RotorTab t = make_tab(); return t; }
inline int rotor_of(int tuple, int kvh, int seed) { return (tuple + kvh + seed) & 15; }
inline float stage_scale(int n) {
    const float e = u2f(uint32_t(127 - (n >> 1)) << 23);
    return (n & 1) ? e * 0.70710678118654752f : e;
}
inline void so4(const float m[4][4], const float x[4], float y[4]) {
    y[0] = fmaf(m[0][3], x[3], fmaf(m[0][2], x[2], fmaf(m[0][1], x[1], m[0][0] * x[0])));
    y[1] = fmaf(m[1][3], x[3], fmaf(m[1][2], x[2], fmaf(m[1][1], x[1], m[1][0] * x[0])));
    y[2] = fmaf(m[2][3], x[3], fmaf(m[2][2], x[2], fmaf(m[2][1], x[1], m[2][0] * x[0])));
    y[3] = fmaf(m[3][3], x[3], fmaf(m[3][2], x[2], fmaf(m[3][1], x[1], m[3][0] * x[0])));
}
inline void so4_t(const float m[4][4], const float x[4], float y[4]) {
    y[0] = fmaf(m[3][0], x[3], fmaf(m[2][0], x[2], fmaf(m[1][0], x[1], m[0][0] * x[0])));
    y[1] = fmaf(m[3][1], x[3], fmaf(m[2][1], x[2], fmaf(m[1][1], x[1], m[0][1] * x[0])));
    y[2] = fmaf(m[3][2], x[3], fmaf(m[2][2], x[2], fmaf(m[1][2], x[1], m[0][2] * x[0])));
    y[3] = fmaf(m[3][3], x[3], fmaf(m[2][3], x[2], fmaf(m[1][3], x[1], m[0][3] * x[0])));
}

inline void rotate_128(const float *x, float *y, int kvh, int seed, int n_stage) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (n_stage < 0) { std::memmove(y, x, 128 * 4); return; }
    for (int j = 0; j < 32; ++j) {
        const float in[4] = {x[4 * j], x[4 * j + 1], x[4 * j + 2], x[4 * j + 3]};
        so4(tab().m[rotor_of(j, kvh, seed)], in, y + 4 * j);
    }
    for (int s = 0; s < n_stage; ++s)
        for (int j = 0; j < 32; ++j)
            if (!((j >> s) & 1))
                for (int i = 0; i < 4; ++i) {
                    float &a = y[4 * j + i], &b = y[4 * (j | (1 << s)) + i];
                    const float u = a + b, w = a - b;
                    a = u; b = w;
                }
    const float sc = stage_scale(n_stage);
    for (int i = 0; i < 128; ++i) y[i] *= sc;
}

inline void inv_rotate_128(const float *y, float *x, int kvh, int seed, int n_stage) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    std::memmove(x, y, 128 * 4);
    if (n_stage < 0) return;
    for (int s = n_stage - 1; s >= 0; --s)
        for (int j = 0; j < 32; ++j)
            if (!((j >> s) & 1))
                for (int i = 0; i < 4; ++i) {
                    float &a = x[4 * j + i], &b = x[4 * (j | (1 << s)) + i];
                    const float u = a + b, w = a - b;
                    a = u; b = w;
                }
    const float sc = stage_scale(n_stage);
    for (int j = 0; j < 32; ++j) {
        const float in[4] = {x[4 * j] * sc, x[4 * j + 1] * sc, x[4 * j + 2] * sc, x[4 * j + 3] * sc};
        so4_t(tab().m[rotor_of(j, kvh, seed)], in, x + 4 * j);
    }
}

struct QFit { uint32_t hdr; float inv, z; };
inline QFit fit(CascadeKvType t, float lo, float hi) {
    float s, z = 0.0f;
    if (t == CascadeKvType::ROTOR4) {
        z = h2f(f2h(lo + 0.0f));
        s = (hi - lo) * (1.0f / 15.0f);
    } else {
        s = (-lo > hi ? -lo : hi) * (1.0f / 127.0f);
    }
    const uint16_t sh = f2h(s);
    const float sf = h2f(sh);
    return {uint32_t(sh) | (uint32_t(f2h(z)) << 16), sf > 0.0f ? 1.0f / sf : 0.0f, z};
}
inline uint32_t code4(float x, const QFit &q) { return uint32_t(int(fminf(fmaxf(rintf((x - q.z) * q.inv), 0.f), 15.f))); }
inline int code8(float x, const QFit &q) { return int(fminf(fmaxf(rintf(x * q.inv), -127.f), 127.f)); }
inline int win_row(int pos) { return pos < CASCADE_KV_SINK ? pos : CASCADE_KV_SINK + pos % CASCADE_KV_RING; }
inline float kexp(float x) { return exp2f(x * 1.4426950408889634f); }

inline void pack_row_128(CascadeKvType t, const float *x, uint8_t *row) {
    const bool q4 = t == CascadeKvType::ROTOR4;
    if (q4) std::memset(row, 0, 64);
    for (int g = 0; g < 2; ++g) {
        const float *xg = x + g * 64;
        float lo = xg[0], hi = xg[0];
        for (int i = 1; i < 64; ++i) { lo = xg[i] < lo ? xg[i] : lo; hi = xg[i] > hi ? xg[i] : hi; }
        const QFit q = fit(t, lo, hi);
        std::memcpy(row + (q4 ? 64 : 128) + 4 * g, &q.hdr, 4);
        for (int i = 0; i < 64; ++i) {
            const int d = g * 64 + i;
            if (q4) row[d / 2] = uint8_t(row[d / 2] | (code4(xg[i], q) << (4 * (d & 1))));
            else    row[d] = uint8_t(code8(xg[i], q));
        }
    }
}

// Mirror of c3_kvr_load_open<TY> in cascade.hip (lane l in [0..15] unpacks dims 8*l..8*l+7).
inline void load_open_lane(CascadeKvType t, const uint8_t *row_ptr, int l, float f8[8], float &s, float &z) {
    if (t == CascadeKvType::F16) {
        for (int i = 0; i < 8; ++i) {
            uint16_t h;
            std::memcpy(&h, row_ptr + 2 * (8 * l + i), 2);
            f8[i] = h2f(h);
        }
        s = 1.0f;
        z = 0.0f;
    } else if (t == CascadeKvType::ROTOR4) {
        uint32_t w0, hdr;
        std::memcpy(&w0, row_ptr + 4 * l, 4);
        std::memcpy(&hdr, row_ptr + 64 + 4 * (l >> 3), 4);
        const uint32_t a = w0 & 0x0F0F0F0Fu;
        const uint32_t b = (w0 >> 4) & 0x0F0F0F0Fu;
        for (int i = 0; i < 4; ++i) {
            f8[2 * i] = float((a >> (8 * i)) & 255u);
            f8[2 * i + 1] = float((b >> (8 * i)) & 255u);
        }
        s = h2f(uint16_t(hdr));
        z = h2f(uint16_t(hdr >> 16));
    } else {
        uint32_t ux, uy, hdr;
        std::memcpy(&ux, row_ptr + 8 * l, 4);
        std::memcpy(&uy, row_ptr + 8 * l + 4, 4);
        std::memcpy(&hdr, row_ptr + 128 + 4 * (l >> 3), 4);
        const uint32_t a = ux ^ 0x80808080u;
        const uint32_t b = uy ^ 0x80808080u;
        for (int i = 0; i < 4; ++i) {
            f8[i] = float((a >> (8 * i)) & 255u);
            f8[i + 4] = float((b >> (8 * i)) & 255u);
        }
        s = h2f(uint16_t(hdr));
        z = -128.0f * s;
    }
}

struct LowbitLayerCache {
    CascadeKvType type;
    int cap;
    int seed;
    std::vector<uint8_t> kq, vq;
    std::vector<uint16_t> kf, vf;

    LowbitLayerCache(CascadeKvType t, int capacity, int layer_seed) : type(t), cap(capacity), seed(layer_seed) {
        const size_t rb = cascade_kv_row_bytes(t);
        kq.assign(size_t(cap) * 2u * rb, 0);
        vq.assign(size_t(cap) * 2u * rb, 0);
        kf.assign(size_t(CASCADE_KV_WIN_ROWS) * 2u * 128u, 0);
        vf.assign(size_t(CASCADE_KV_WIN_ROWS) * 2u * 128u, 0);
    }

    // Exact CPU mirror of save_kv_lowbit for sub-batch [t0 .. t0 + nb).
    void save_subbatch(const float *k_batch, const float *v_batch, int base_pos, int t0, int nb) {
        const size_t rb = cascade_kv_row_bytes(type);
        for (int tb = 0; tb < nb; ++tb) {
            const int t = t0 + tb;
            const int pos = base_pos + t;
            const int wr = win_row(pos);
            for (int kvh = 0; kvh < 2; ++kvh) {
                float rk[128], rv[128];
                rotate_128(k_batch + size_t(t) * 256u + size_t(kvh) * 128u, rk, kvh, seed, CASCADE_KV_ROTOR_STAGES);
                rotate_128(v_batch + size_t(t) * 256u + size_t(kvh) * 128u, rv, kvh, seed, CASCADE_KV_ROTOR_STAGES);
                uint16_t *kfp = kf.data() + (size_t(wr) * 2u + size_t(kvh)) * 128u;
                uint16_t *vfp = vf.data() + (size_t(wr) * 2u + size_t(kvh)) * 128u;
                for (int d = 0; d < 128; ++d) {
                    kfp[d] = f2h(rk[d]);
                    vfp[d] = f2h(rv[d]);
                }
                pack_row_128(type, rk, kq.data() + (size_t(pos) * 2u + size_t(kvh)) * rb);
                pack_row_128(type, rv, vq.data() + (size_t(pos) * 2u + size_t(kvh)) * rb);
            }
        }
    }

    // Exact CPU mirror of attention_lowbit (32 sub-waves, 8 waves, identical merge order).
    void attn_subbatch(const float *q_batch, float *out_batch, int base_pos, int t0, int nb) const {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        constexpr float SCALE = 0.08838834765f;
        constexpr float NONE_M = -3e30f;
        const size_t rb = cascade_kv_row_bytes(type);

        for (int tb = 0; tb < nb; ++tb) {
            const int t = t0 + tb;
            const int pos = base_pos + t;
            const int n = pos + 1;
            const int sink = std::min(CASCADE_KV_SINK, n);
            const int rec = std::max(sink, n - CASCADE_KV_RECENT);
            const int nf = sink + (n - rec);

            for (int h = 0; h < CASCADE_N_Q_HEAD; ++h) {
                const int kvh = h / CASCADE_GQA;
                float sq[128];
                rotate_128(q_batch + size_t(t) * 4096u + size_t(h) * 128u, sq, kvh, seed, CASCADE_KV_ROTOR_STAGES);

                float qr[16][8], qs[16];
                for (int l = 0; l < 16; ++l) {
                    qs[l] = 0.f;
                    for (int i = 0; i < 8; ++i) {
                        qr[l][i] = sq[8 * l + i] * SCALE;
                        qs[l] += qr[l][i];
                    }
                }

                float partial_o[8][128]{};
                float partial_m[8]{};
                float partial_l[8]{};

                for (int wave = 0; wave < 8; ++wave) {
                    float sw_m[4], sw_l[4];
                    float sw_o[4][128]{};
                    for (int sub = 0; sub < 4; ++sub) {
                        const int sw_id = wave * 4 + sub;
                        float m = NONE_M, l_sum = 0.f;
                        float z_acc[16]{};
                        float o[16][8]{};

                        auto step_key = [&](int key_pos, bool use_f16) {
                            float dot_lane[16];
                            for (int l = 0; l < 16; ++l) {
                                float kf8[8], ks, kz;
                                if (use_f16) {
                                    const size_t wr = size_t(win_row(key_pos)) * 2u + size_t(kvh);
                                    load_open_lane(CascadeKvType::F16,
                                                   reinterpret_cast<const uint8_t *>(kf.data() + wr * 128u), l, kf8, ks,
                                                   kz);
                                    float d = qr[l][0] * kf8[0];
                                    for (int i = 1; i < 8; ++i) d = fmaf(qr[l][i], kf8[i], d);
                                    dot_lane[l] = d;
                                } else {
                                    const size_t off = (size_t(key_pos) * 2u + size_t(kvh)) * rb;
                                    load_open_lane(type, kq.data() + off, l, kf8, ks, kz);
                                    float d = qr[l][0] * kf8[0];
                                    for (int i = 1; i < 8; ++i) d = fmaf(qr[l][i], kf8[i], d);
                                    dot_lane[l] = fmaf(ks, d, kz * qs[l]);
                                }
                            }
                            // Exact butterfly sum matching g9_sum16 (xor 8, 4, 2, 1).
                            float sc = 0.f;
                            {
                                float tmp[16];
                                std::memcpy(tmp, dot_lane, sizeof(tmp));
                                for (int off : {8, 4, 2, 1}) {
                                    float next[16];
                                    for (int l = 0; l < 16; ++l) next[l] = tmp[l] + tmp[l ^ off];
                                    std::memcpy(tmp, next, sizeof(tmp));
                                }
                                sc = tmp[0];
                            }
                            if (l_sum == 0.f || sc > m) {
                                const float a = l_sum > 0.f ? kexp(m - sc) : 0.f;
                                m = sc;
                                l_sum *= a;
                                for (int l = 0; l < 16; ++l) {
                                    z_acc[l] *= a;
                                    for (int i = 0; i < 8; ++i) o[l][i] *= a;
                                }
                            }
                            const float w = kexp(sc - m);
                            l_sum += w;
                            for (int l = 0; l < 16; ++l) {
                                float vf8[8], vs, vz;
                                if (use_f16) {
                                    const size_t wr = size_t(win_row(key_pos)) * 2u + size_t(kvh);
                                    load_open_lane(CascadeKvType::F16,
                                                   reinterpret_cast<const uint8_t *>(vf.data() + wr * 128u), l, vf8, vs,
                                                   vz);
                                    for (int i = 0; i < 8; ++i) o[l][i] = fmaf(w, vf8[i], o[l][i]);
                                } else {
                                    const size_t off = (size_t(key_pos) * 2u + size_t(kvh)) * rb;
                                    load_open_lane(type, vq.data() + off, l, vf8, vs, vz);
                                    const float ws = w * vs;
                                    z_acc[l] = fmaf(w, vz, z_acc[l]);
                                    for (int i = 0; i < 8; ++i) o[l][i] = fmaf(ws, vf8[i], o[l][i]);
                                }
                            }
                        };

                        for (int j = sink + sw_id; j < rec; j += 32)
                            step_key(j, false);
                        for (int f = sw_id; f < nf; f += 32)
                            step_key(f < sink ? f : rec + (f - sink), true);

                        sw_m[sub] = m;
                        sw_l[sub] = l_sum;
                        for (int l = 0; l < 16; ++l)
                            for (int i = 0; i < 8; ++i)
                                sw_o[sub][8 * l + i] = o[l][i] + z_acc[l];
                    }
                    // Merge (0,1) and (2,3), then (01,23).
                    auto merge2 = [](float m0, float l0, const float o0[128], float m1, float l1, const float o1[128],
                                     float &mo, float &lo, float oo[128]) {
                        const float mn = (l0 > 0.f && l1 > 0.f) ? fmaxf(m0, m1) : (l1 > 0.f ? m1 : m0);
                        const float a = l0 > 0.f ? kexp(m0 - mn) : 0.f;
                        const float b = l1 > 0.f ? kexp(m1 - mn) : 0.f;
                        mo = mn;
                        lo = l0 * a + l1 * b;
                        for (int d = 0; d < 128; ++d) oo[d] = o0[d] * a + o1[d] * b;
                    };
                    float m01, l01, o01[128], m23, l23, o23[128];
                    merge2(sw_m[0], sw_l[0], sw_o[0], sw_m[1], sw_l[1], sw_o[1], m01, l01, o01);
                    merge2(sw_m[2], sw_l[2], sw_o[2], sw_m[3], sw_l[3], sw_o[3], m23, l23, o23);
                    merge2(m01, l01, o01, m23, l23, o23, partial_m[wave], partial_l[wave], partial_o[wave]);
                }

                float mx = NONE_M;
                for (int w = 0; w < 8; ++w)
                    if (partial_l[w] > 0.f)
                        mx = fmaxf(mx, partial_m[w]);
                float acc[128]{};
                float sum_l = 0.f;
                for (int w = 0; w < 8; ++w) {
                    if (partial_l[w] > 0.f) {
                        const float wt = kexp(partial_m[w] - mx);
                        sum_l = fmaf(partial_l[w], wt, sum_l);
                        for (int d = 0; d < 128; ++d)
                            acc[d] = fmaf(wt, partial_o[w][d], acc[d]);
                    }
                }
                const float inv = sum_l > 0.f ? 1.f / sum_l : 0.f;
                for (int d = 0; d < 128; ++d) acc[d] *= inv;
                inv_rotate_128(acc, out_batch + size_t(t) * 4096u + size_t(h) * 128u, kvh, seed,
                               CASCADE_KV_ROTOR_STAGES);
            }
        }
    }

    // Sub-batched forward (exact mirror of Cascade::forward low-bit loop).
    void forward_batch(const float *q_batch, const float *k_batch, const float *v_batch, float *out_batch,
                       int base_pos, int batch) {
        for (int t0 = 0; t0 < batch; t0 += CASCADE_KV_SUBBATCH) {
            const int nb = std::min(CASCADE_KV_SUBBATCH, batch - t0);
            save_subbatch(k_batch, v_batch, base_pos, t0, nb);
            attn_subbatch(q_batch, out_batch, base_pos, t0, nb);
        }
    }
};

} // namespace c3_ref

static void test_rotor4_and_q8_cpu_reference_and_verify_parity() {
    uint32_t rng = 0xCAFEBABEu;
    auto randf = [&]() -> float {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return (float(rng & 0xFFFFu) / 32768.0f) - 1.0f;
    };

    // 1. Rotation orthogonality & inner-product preservation across all 6 Cascade attention layer seeds.
    const int attn_seeds[6] = {5, 12, 19, 26, 33, 42};
    for (int seed : attn_seeds) {
        for (int kvh = 0; kvh < 2; ++kvh) {
            float q[128], k[128], rq[128], rk[128], q_back[128];
            for (int d = 0; d < 128; ++d) {
                q[d] = randf() * 2.0f;
                k[d] = randf() * 2.0f;
            }
            c3_ref::rotate_128(q, rq, kvh, seed, CASCADE_KV_ROTOR_STAGES);
            c3_ref::rotate_128(k, rk, kvh, seed, CASCADE_KV_ROTOR_STAGES);
            c3_ref::inv_rotate_128(rq, q_back, kvh, seed, CASCADE_KV_ROTOR_STAGES);
            float max_rt_err = 0.f;
            double dot_orig = 0.0, dot_rot = 0.0;
            for (int d = 0; d < 128; ++d) {
                max_rt_err = std::max(max_rt_err, std::fabs(q[d] - q_back[d]));
                dot_orig += double(q[d]) * double(k[d]);
                dot_rot += double(rq[d]) * double(rk[d]);
            }
            CHECK(max_rt_err < 1e-5f);
            CHECK(std::fabs(dot_orig - dot_rot) < 1e-4);
        }
    }

    // 2. Pack/unpack bit-exact lane round-trip for ROTOR4 (72 B) and Q8_0 (136 B), including edge cases.
    for (CascadeKvType kv : {CascadeKvType::ROTOR4, CascadeKvType::Q8_0}) {
        const size_t rb = cascade_kv_row_bytes(kv);
        std::vector<uint8_t> row(rb);
        float src[128], dq[128];
        for (int mode = 0; mode < 4; ++mode) {
            for (int d = 0; d < 128; ++d) {
                if (mode == 0) src[d] = 0.0f;
                else if (mode == 1) src[d] = -0.0f;
                else if (mode == 2) src[d] = 3.25f;
                else src[d] = randf() * 5.0f + (d == 17 ? 24.0f : 0.0f);
            }
            c3_ref::pack_row_128(kv, src, row.data());
            for (int l = 0; l < 16; ++l) {
                float f8[8], s, z;
                c3_ref::load_open_lane(kv, row.data(), l, f8, s, z);
                for (int i = 0; i < 8; ++i)
                    dq[8 * l + i] = fmaf(s, f8[i], z);
            }
            if (mode <= 2) {
                for (int d = 0; d < 128; ++d)
                    CHECK(std::fabs(dq[d] - src[d]) < 1e-3f);
            } else {
                double num = 0.0, na = 0.0, nb = 0.0;
                for (int d = 0; d < 128; ++d) {
                    num += double(src[d]) * double(dq[d]);
                    na += double(src[d]) * double(src[d]);
                    nb += double(dq[d]) * double(dq[d]);
                }
                const double cos_sim = num / std::sqrt(na * nb);
                CHECK(cos_sim > (kv == CascadeKvType::Q8_0 ? 0.9999 : 0.992));
            }
        }
    }

    // 3. Full 160-token sequence (crosses sink=8, recent=64, ring=96, sub-batch=32 & prefill=128):
    //    - Accuracy vs exact FP32 attention (with outlier channels!).
    //    - Bit-exact (memcmp == 0) parity between sequential decode (batch=1), prefill (batch=128),
    //      and verify_n (batch=1..16) INCLUDING partial rollbacks that dirty future ring slots!
    constexpr int N = 160;
    std::vector<float> Q_all(size_t(N) * 4096u), K_all(size_t(N) * 256u), V_all(size_t(N) * 256u);
    for (int t = 0; t < N; ++t) {
        for (int i = 0; i < 4096; ++i) Q_all[size_t(t) * 4096u + size_t(i)] = randf() * 0.75f;
        for (int i = 0; i < 256; ++i) {
            float kv_v = randf() * 0.75f;
            // Inject realistic outlier channels on dims 3 and 71 to exercise rotation outlier spreading.
            if ((i % 128) == 3) kv_v += 4.5f;
            if ((i % 128) == 71) kv_v -= 3.5f;
            K_all[size_t(t) * 256u + size_t(i)] = kv_v;
            V_all[size_t(t) * 256u + size_t(i)] = randf() * 0.75f;
        }
    }

    // Exact FP32 reference attention at pos = 50 (pure FP16 window) and pos = 159 (sink + quantized + recent ring).
    auto fp32_ref_attn = [&](int pos, std::vector<float> &out_h) {
        out_h.assign(4096u, 0.f);
        constexpr double SCALE = 0.08838834765;
        for (int h = 0; h < 32; ++h) {
            const int kvh = h / 16;
            const float *qh = Q_all.data() + size_t(pos) * 4096u + size_t(h) * 128u;
            std::vector<double> sc(size_t(pos + 1));
            double mx = -1e300;
            for (int j = 0; j <= pos; ++j) {
                const float *kj = K_all.data() + size_t(j) * 256u + size_t(kvh) * 128u;
                double d = 0.0;
                for (int i = 0; i < 128; ++i) d += double(qh[i]) * double(kj[i]);
                sc[size_t(j)] = d * SCALE;
                if (sc[size_t(j)] > mx) mx = sc[size_t(j)];
            }
            double sum = 0.0;
            double acc[128]{};
            for (int j = 0; j <= pos; ++j) {
                const double w = std::exp(sc[size_t(j)] - mx);
                sum += w;
                const float *vj = V_all.data() + size_t(j) * 256u + size_t(kvh) * 128u;
                for (int i = 0; i < 128; ++i) acc[i] += w * double(vj[i]);
            }
            for (int i = 0; i < 128; ++i)
                out_h[size_t(h) * 128u + size_t(i)] = float(acc[i] / sum);
        }
    };
    std::vector<float> ref_p50, ref_p159;
    fp32_ref_attn(50, ref_p50);
    fp32_ref_attn(159, ref_p159);

    for (CascadeKvType kv : {CascadeKvType::ROTOR4, CascadeKvType::Q8_0}) {
        // A. Sequential decode (batch = 1) for all 160 tokens.
        c3_ref::LowbitLayerCache c_dec(kv, N + 32, /*seed=*/19);
        std::vector<float> out_dec(size_t(N) * 4096u, 0.f);
        for (int t = 0; t < N; ++t) {
            c_dec.forward_batch(Q_all.data() + size_t(t) * 4096u, K_all.data() + size_t(t) * 256u,
                                V_all.data() + size_t(t) * 256u, out_dec.data() + size_t(t) * 4096u, t, 1);
        }

        // Check accuracy vs FP32 reference.
        auto cos_sim = [](const float *a, const float *b, size_t n) {
            double num = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < n; ++i) {
                num += double(a[i]) * double(b[i]);
                na += double(a[i]) * double(a[i]);
                nb += double(b[i]) * double(b[i]);
            }
            return num / std::sqrt(na * nb);
        };
        const double cos_p50 = cos_sim(out_dec.data() + 50u * 4096u, ref_p50.data(), 4096u);
        const double cos_p159 = cos_sim(out_dec.data() + 159u * 4096u, ref_p159.data(), 4096u);
        CHECK(cos_p50 > 0.99995); // pure FP16 window!
        CHECK(cos_p159 > (kv == CascadeKvType::Q8_0 ? 0.9998 : 0.992));

        // B. Prefill (batch=128) + verify_n (batch=1..16) with simulated partial rollbacks!
        c3_ref::LowbitLayerCache c_bat(kv, N + 32, /*seed=*/19);
        std::vector<float> out_bat(size_t(N) * 4096u, 0.f);
        // Prefill first 128 tokens in one batch=128 call (internally sub-batched at 32).
        c_bat.forward_batch(Q_all.data(), K_all.data(), V_all.data(), out_bat.data(), 0, 128);

        // Now advance from 128 to 160 using verify_n batches of widths 1..16 WITH bogus speculative
        // tail tokens that get rolled back (verifying ring slack 96 >= 64 + 16 never corrupts history!).
        int cur = 128;
        const int widths[] = {16, 7, 11, 5, 1};
        const int accepts[] = {9, 4, 11, 3, 1}; // sum = 28, remaining 4 done with K=4
        std::vector<float> bogus_q(16u * 4096u, 99.f), bogus_k(16u * 256u, -77.f), bogus_v(16u * 256u, 55.f);
        std::vector<float> tmp_out(16u * 4096u, 0.f);
        for (int step = 0; step < 5 && cur < N; ++step) {
            const int K = widths[step];
            const int acc = std::min(accepts[step], N - cur);
            // Build K-token speculative batch: first `acc` tokens real, remaining `K - acc` bogus!
            std::vector<float> qk(size_t(K) * 4096u), kk(size_t(K) * 256u), vk(size_t(K) * 256u);
            for (int j = 0; j < K; ++j) {
                if (j < acc) {
                    std::memcpy(qk.data() + size_t(j) * 4096u, Q_all.data() + size_t(cur + j) * 4096u, 4096u * 4);
                    std::memcpy(kk.data() + size_t(j) * 256u, K_all.data() + size_t(cur + j) * 256u, 256u * 4);
                    std::memcpy(vk.data() + size_t(j) * 256u, V_all.data() + size_t(cur + j) * 256u, 256u * 4);
                } else {
                    std::memcpy(qk.data() + size_t(j) * 4096u, bogus_q.data(), 4096u * 4);
                    std::memcpy(kk.data() + size_t(j) * 256u, bogus_k.data(), 256u * 4);
                    std::memcpy(vk.data() + size_t(j) * 256u, bogus_v.data(), 256u * 4);
                }
            }
            c_bat.forward_batch(qk.data(), kk.data(), vk.data(), tmp_out.data(), cur, K);
            // Save the accepted verify_n outputs, and on partial accept simulate commit_verify replay of [0..acc).
            std::memcpy(out_bat.data() + size_t(cur) * 4096u, tmp_out.data(), size_t(acc) * 4096u * 4);
            if (acc < K && acc > 0) {
                std::vector<float> replay_out(size_t(acc) * 4096u);
                c_bat.forward_batch(Q_all.data() + size_t(cur) * 4096u, K_all.data() + size_t(cur) * 256u,
                                    V_all.data() + size_t(cur) * 256u, replay_out.data(), cur, acc);
                CHECK(std::memcmp(replay_out.data(), out_bat.data() + size_t(cur) * 4096u,
                                  size_t(acc) * 4096u * 4) == 0);
            }
            cur += acc;
        }
        if (cur < N) {
            const int rem = N - cur;
            c_bat.forward_batch(Q_all.data() + size_t(cur) * 4096u, K_all.data() + size_t(cur) * 256u,
                                V_all.data() + size_t(cur) * 256u, out_bat.data() + size_t(cur) * 4096u, cur, rem);
        }

        // ASSERT 100% BIT-FOR-BIT EQUALITY across ALL 160 tokens x 32 heads x 128 dims!
        CHECK(std::memcmp(out_dec.data(), out_bat.data(), size_t(N) * 4096u * sizeof(float)) == 0);
        // Also assert live quantized K/V rows [0..N) match byte-for-byte!
        const size_t live_q = size_t(N) * 2u * cascade_kv_row_bytes(kv);
        CHECK(std::memcmp(c_dec.kq.data(), c_bat.kq.data(), live_q) == 0);
        CHECK(std::memcmp(c_dec.vq.data(), c_bat.vq.data(), live_q) == 0);
        // And live sink [0..8) + recent [N-64..N) FP16 window rows match byte-for-byte!
        for (int t = 0; t < CASCADE_KV_SINK; ++t) {
            const size_t off = size_t(c3_ref::win_row(t)) * 256u;
            CHECK(std::memcmp(c_dec.kf.data() + off, c_bat.kf.data() + off, 256u * 2) == 0);
            CHECK(std::memcmp(c_dec.vf.data() + off, c_bat.vf.data() + off, 256u * 2) == 0);
        }
        for (int t = N - CASCADE_KV_RECENT; t < N; ++t) {
            const size_t off = size_t(c3_ref::win_row(t)) * 256u;
            CHECK(std::memcmp(c_dec.kf.data() + off, c_bat.kf.data() + off, 256u * 2) == 0);
            CHECK(std::memcmp(c_dec.vf.data() + off, c_bat.vf.data() + off, 256u * 2) == 0);
        }
    }
}

static void test_rsplit_quant_alignment_and_slicing() {
    // 1. Supported rank counts: R in {2, 4, 8}.
    CHECK(!cascade_rs_valid_ranks(0));
    CHECK(!cascade_rs_valid_ranks(1));
    CHECK(cascade_rs_valid_ranks(2));
    CHECK(!cascade_rs_valid_ranks(3));
    CHECK(cascade_rs_valid_ranks(4));
    CHECK(!cascade_rs_valid_ranks(5));
    CHECK(!cascade_rs_valid_ranks(6));
    CHECK(!cascade_rs_valid_ranks(7));
    CHECK(cascade_rs_valid_ranks(8));
    CHECK(!cascade_rs_valid_ranks(9));

    // 2. Quant block alignment across ALL ggml quant families:
    //    - K-quants Q4_K, Q5_K, Q6_K (blck=256) on K=4096 (ssm_out, attn_output)
    //    - Legacy/IQ/Q2_0 quants Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL (blck=32), Q2_0 (blck=64), F16/BF16 (blck=1)
    for (int R : {2, 4, 8}) {
        // K = 4096 (ssm_out, attn_output) works for EVERY block size including Q4_K/Q5_K/Q6_K (256)!
        for (int64_t blck : {1, 32, 64, 256}) {
            const int64_t al = cascade_rs_align(blck, CASCADE_SSM_INNER, R);
            CHECK(al > 0);
            CHECK((al % blck) == 0);
            CHECK((al % 32) == 0);
            int64_t sum = 0;
            for (int r = 0; r < R; ++r) {
                const auto rng = cascade_rs_range(CASCADE_SSM_INNER, r, R, al, 0);
                CHECK(rng.off == sum);
                CHECK(rng.len == CASCADE_SSM_INNER / R);
                CHECK((rng.len % blck) == 0);
                CHECK((rng.off % blck) == 0);
                sum += rng.len;
            }
            CHECK(sum == CASCADE_SSM_INNER);
        }

        // K = 1856 (expert_ff) and K = 3712 (shared_ff): QK_K=256 is illegal in GGUF (1856%256=64, 3712%256=128)
        // and must be rejected cleanly, while blck in {1, 32, 64} uses exact 64-element v4-group alignment!
        CHECK(cascade_rs_align(256, CASCADE_EXPERT_FF, R) == 0);
        CHECK(cascade_rs_align(256, CASCADE_SHEXP_FF, R) == 0);
        CHECK(throws_ex<std::invalid_argument>([&] { (void)cascade_moe_slice(0, 0, R, 256, 32); }));
        CHECK(throws_ex<std::invalid_argument>([&] { (void)cascade_moe_slice(0, 0, R, 32, 256); }));

        for (int64_t blck : {1, 32, 64}) {
            const int64_t a_exp = cascade_rs_align(blck, CASCADE_EXPERT_FF, R);
            const int64_t a_sh = cascade_rs_align(blck, CASCADE_SHEXP_FF, R);
            CHECK(a_exp == 64); // zero v4 64-row group padding waste + exact affine_dot 64-row expert stride!
            CHECK(a_sh == 64);

            std::vector<int64_t> exp_totals(size_t(R), 0), sh_totals(size_t(R), 0);
            for (int m = 0; m < CASCADE_N_MOE; ++m) {
                int64_t exp_off = 0, sh_off = 0;
                for (int r = 0; r < R; ++r) {
                    const auto ms = cascade_moe_slice(m, r, R, blck, blck);
                    CHECK(ms.exp_rng.off == exp_off);
                    CHECK(ms.shexp_rng.off == sh_off);
                    CHECK(ms.exp_rng.len > 0 && (ms.exp_rng.len % 64) == 0 && (ms.exp_rng.len % blck) == 0);
                    CHECK(ms.shexp_rng.len > 0 && (ms.shexp_rng.len % 64) == 0 && (ms.shexp_rng.len % blck) == 0);
                    exp_off += ms.exp_rng.len;
                    sh_off += ms.shexp_rng.len;
                    exp_totals[size_t(r)] += ms.exp_rng.len;
                    sh_totals[size_t(r)] += ms.shexp_rng.len;
                }
                CHECK(exp_off == CASCADE_EXPERT_FF);
                CHECK(sh_off == CASCADE_SHEXP_FF);
            }
            // Rotation across 23 MoE layers keeps total rows per card balanced to within 64 rows (1 single alignment unit!).
            const int64_t exp_min = *std::min_element(exp_totals.begin(), exp_totals.end());
            const int64_t exp_max = *std::max_element(exp_totals.begin(), exp_totals.end());
            CHECK(exp_max - exp_min <= 64);
            const int64_t sh_min = *std::min_element(sh_totals.begin(), sh_totals.end());
            const int64_t sh_max = *std::max_element(sh_totals.begin(), sh_totals.end());
            CHECK(sh_max - sh_min <= 64);
            if (R == 2) {
                CHECK(exp_totals[0] == 12 * 960 + 11 * 896);
                CHECK(exp_totals[1] == 11 * 960 + 12 * 896);
                CHECK(sh_totals[0] == 23 * 1856);
                CHECK(sh_totals[1] == 23 * 1856);
            }
        }
    }

    // 3. Exact SSM 5-section (z, x, B, C, dt) and 3-section (conv x, B, C) disjoint complete coverage.
    for (int R : {1, 2, 4, 8}) {
        std::vector<int> in_cov(CASCADE_SSM_IN_ROWS, 0);
        std::vector<int> conv_cov(CASCADE_SSM_CONV_CH, 0);
        std::vector<int> head_cov(CASCADE_SSM_V_HEADS, 0);
        std::vector<int> norm_cov(CASCADE_SSM_INNER, 0);
        std::vector<int> outk_cov(CASCADE_SSM_INNER, 0);
        size_t sum_state_bytes = 0;

        for (int r = 0; r < R; ++r) {
            const auto s = cascade_ssm_slice(r, R);
            CHECK(s.v_heads == CASCADE_SSM_V_HEADS / R);
            CHECK(s.k_heads == CASCADE_SSM_K_HEADS / R);
            CHECK(s.inner == CASCADE_SSM_INNER / R);
            CHECK(s.bc_dim == 1024 / R);
            CHECK(s.conv_ch == CASCADE_SSM_CONV_CH / R);
            CHECK(s.in_rows == CASCADE_SSM_IN_ROWS / R);
            CHECK((s.conv_ch % 64) == 0);
            CHECK((s.in_rows % 8) == 0); // exact affine_dot 8-row grid!
            sum_state_bytes += s.state_bytes;

            int64_t in_sum = 0;
            for (int k = 0; k < 5; ++k) {
                in_sum += s.in_sec[k].len;
                for (int64_t i = s.in_sec[k].off; i < s.in_sec[k].off + s.in_sec[k].len; ++i)
                    ++in_cov[size_t(i)];
            }
            CHECK(in_sum == s.in_rows);

            int64_t conv_sum = 0;
            for (int k = 0; k < 3; ++k) {
                conv_sum += s.conv_sec[k].len;
                for (int64_t i = s.conv_sec[k].off; i < s.conv_sec[k].off + s.conv_sec[k].len; ++i)
                    ++conv_cov[size_t(i)];
            }
            CHECK(conv_sum == s.conv_ch);

            for (int64_t i = s.head_rng.off; i < s.head_rng.off + s.head_rng.len; ++i)
                ++head_cov[size_t(i)];
            for (int64_t i = s.norm_rng.off; i < s.norm_rng.off + s.norm_rng.len; ++i)
                ++norm_cov[size_t(i)];
            for (int64_t i = s.out_k_rng.off; i < s.out_k_rng.off + s.out_k_rng.len; ++i)
                ++outk_cov[size_t(i)];
        }
        CHECK(sum_state_bytes == CASCADE_SSM_LAYER_BYTES);
        for (int v : in_cov) CHECK(v == 1);
        for (int v : conv_cov) CHECK(v == 1);
        for (int v : head_cov) CHECK(v == 1);
        for (int v : norm_cov) CHECK(v == 1);
        for (int v : outk_cov) CHECK(v == 1);
    }

    // 4. Exact Attention Q/KV sharding & KV VRAM halving across f16, q8_0, and rotor4.
    for (int R : {2, 4, 8}) {
        std::vector<int> q_cov(CASCADE_N_Q_HEAD * CASCADE_HEAD_DIM, 0);
        std::vector<int> outk_cov(CASCADE_N_Q_HEAD * CASCADE_HEAD_DIM, 0);
        for (int r = 0; r < R; ++r) {
            const auto a = cascade_attn_slice(r, R);
            CHECK(a.n_q_loc == CASCADE_N_Q_HEAD / R);
            CHECK(a.n_kvh_loc == 1);
            CHECK(a.kv_rep == R / 2);
            CHECK(a.kvh_global == r / (R / 2));
            // Every local Q head on rank r maps to global KV head a.kvh_global!
            const int q0 = r * a.n_q_loc;
            for (int h = 0; h < a.n_q_loc; ++h)
                CHECK((q0 + h) / CASCADE_GQA == a.kvh_global);
            for (int64_t i = a.q_rows.off; i < a.q_rows.off + a.q_rows.len; ++i)
                ++q_cov[size_t(i)];
            for (int64_t i = a.out_k_rng.off; i < a.out_k_rng.off + a.out_k_rng.len; ++i)
                ++outk_cov[size_t(i)];
        }
        for (int v : q_cov) CHECK(v == 1);
        for (int v : outk_cov) CHECK(v == 1);
    }
    // 1 KV head/rank halves KV VRAM across all 3 KV types.
    CHECK(cascade_kv_per_tok_n(CascadeKvType::F16, 1) == 512u);
    CHECK(cascade_kv_per_tok_n(CascadeKvType::Q8_0, 1) == 272u);
    CHECK(cascade_kv_per_tok_n(CascadeKvType::ROTOR4, 1) == 144u);
    CHECK(cascade_kv_win_half_bytes_n(1) == 26624u);
    CHECK(cascade_kv_window_bytes_n(CascadeKvType::F16, 1) == 0u);
    CHECK(cascade_kv_window_bytes_n(CascadeKvType::Q8_0, 1) == 53248u);
    CHECK(cascade_kv_window_bytes_n(CascadeKvType::ROTOR4, 1) == 53248u);

    // 5. Sharded LM-head 64-row alignment for R in {2, 4, 8}.
    for (int R : {2, 4, 8}) {
        CHECK((CASCADE_N_VOCAB % (64 * R)) == 0);
        const int v_loc = CASCADE_N_VOCAB / R;
        CHECK(v_loc * R == CASCADE_N_VOCAB);
    }
}

static void test_rsplit_planner_and_vram_balance() {
    constexpr uint64_t MiB = 1ull << 20;
    constexpr uint64_t GiB = 1ull << 30;
    const uint64_t mi25_free = 15800ull * MiB;
    const uint64_t mi25_tot = 16ull * GiB;

    // Env helpers: G9_CASCADE_RS_LM defaults to 1, G9_CASCADE_AUTO_RSPLIT defaults to 0.
    {
        ScopedEnv e_lm("G9_CASCADE_RS_LM");
        ScopedEnv e_auto("G9_CASCADE_AUTO_RSPLIT");
        e_lm.set(nullptr);
        e_auto.set(nullptr);
        CHECK(cascade_rs_lm_env() == true);
        CHECK(cascade_auto_rsplit_env() == false);
        e_lm.set("0");
        e_auto.set("1");
        CHECK(cascade_rs_lm_env() == false);
        CHECK(cascade_auto_rsplit_env() == true);
    }

    // Invalid rank counts rejected.
    std::vector<CascadeLayerCost> q4_layers;
    uint64_t embed_b = 0, head_b = 0, total_w = 0;
    make_q4km_profile(q4_layers, embed_b, head_b, total_w);
    CHECK(throws_ex<std::invalid_argument>([&] {
        plan_cascade_rsplit({0}, q4_layers, embed_b, head_b, {mi25_free}, {mi25_tot});
    }));
    CHECK(throws_ex<std::invalid_argument>([&] {
        plan_cascade_rsplit({0, 1, 2}, q4_layers, embed_b, head_b, {mi25_free, mi25_free, mi25_free},
                            {mi25_tot, mi25_tot, mi25_tot});
    }));

    // Dual-MI25 Q4_K_M under G9_RSPLIT=0,1 with host_embd=1, rs_lm=1, f16 & rotor4 KV.
    {
        CascadePlanOpts opts;
        opts.host_embd = true;
        opts.rs_lm = true;
        opts.kv_type = CascadeKvType::F16;
        auto plan = plan_cascade_rsplit({0, 1}, q4_layers, embed_b, head_b, {mi25_free, mi25_free},
                                        {mi25_tot, mi25_tot}, opts);
        CHECK(plan.rsplit);
        CHECK(plan.rs_lm);
        CHECK(plan.cuts.empty());
        CHECK(plan.fits);
        CHECK(plan.stages.size() == 2);
        for (int r = 0; r < 2; ++r) {
            const auto &st = plan.stages[size_t(r)];
            CHECK(st.lo == 0 && st.hi == CASCADE_N_LAYER);
            CHECK(st.n_ssm == CASCADE_N_SSM);
            CHECK(st.n_attn == CASCADE_N_ATTN);
            CHECK(st.n_moe == CASCADE_N_MOE);
            CHECK(st.n_kvh_loc == 1);
            CHECK(st.has_embed && st.host_embed);
            CHECK(st.has_head);
            CHECK(st.vocab_loc == CASCADE_N_VOCAB / 2);
            CHECK(st.vocab_off == r * (CASCADE_N_VOCAB / 2));
            CHECK(st.state_bytes == uint64_t(CASCADE_N_SSM) * (CASCADE_SSM_LAYER_BYTES / 2u));
            CHECK(st.state_bak_bytes == st.state_bytes);
            CHECK(st.kv_per_tok == uint64_t(CASCADE_N_ATTN) * 512u); // exact half!
            CHECK(st.kv_window_bytes == 0u);
            CHECK(st.scratch == CASCADE_SCRATCH_BYTES + (CASCADE_VERIFY_LOGITS_BYTES / 2u) + CASCADE_COMM_OVERHEAD_BYTES);
        }
        // Weight balance across Card 0 and Card 1 is within ~64 MiB (much tighter than pipeline split's ~1.1 GiB!).
        const uint64_t w0 = plan.stages[0].weights;
        const uint64_t w1 = plan.stages[1].weights;
        const uint64_t wdiff = w0 > w1 ? w0 - w1 : w1 - w0;
        CHECK(wdiff <= 64ull * MiB);
        // Generous context room (> 512K tokens in F16 KV on 2x 16 GiB MI25!).
        CHECK(plan.max_ctx >= 524288);

        // With rotor4 KV: kv_per_tok = 6 * 144 = 864 B/card, window = 6 * 53,248 = 319,488 B/card -> 1M ctx fits!
        CascadePlanOpts r4_opts = opts;
        r4_opts.kv_type = CascadeKvType::ROTOR4;
        auto r4_plan = plan_cascade_rsplit({0, 1}, q4_layers, embed_b, head_b, {mi25_free, mi25_free},
                                           {mi25_tot, mi25_tot}, r4_opts);
        CHECK(r4_plan.fits);
        CHECK(r4_plan.stages[0].kv_per_tok == 6u * 144u);
        CHECK(r4_plan.stages[0].kv_window_bytes == 6u * 53248u);
        CHECK(r4_plan.max_ctx == 1048576);
    }

    // rs_lm=0 puts full head + verify_logits on rank 0 only.
    {
        CascadePlanOpts opts;
        opts.host_embd = true;
        opts.rs_lm = false;
        auto plan = plan_cascade_rsplit({0, 1}, q4_layers, embed_b, head_b, {mi25_free, mi25_free},
                                        {mi25_tot, mi25_tot}, opts);
        CHECK(plan.rsplit && !plan.rs_lm);
        CHECK(plan.stages[0].has_head && plan.stages[0].vocab_loc == CASCADE_N_VOCAB && plan.stages[0].vocab_off == 0);
        CHECK(!plan.stages[1].has_head && plan.stages[1].vocab_loc == 0);
        CHECK(plan.stages[0].weights > plan.stages[1].weights + 200ull * MiB);
        CHECK(plan.stages[0].scratch == CASCADE_SCRATCH_BYTES + CASCADE_VERIFY_LOGITS_BYTES + CASCADE_COMM_OVERHEAD_BYTES);
        CHECK(plan.stages[1].scratch == CASCADE_SCRATCH_BYTES + CASCADE_COMM_OVERHEAD_BYTES);
        CHECK(plan.fits);
    }

    // 4-card & 8-card RSPLIT + duplicate devices (G9_ALLOW_DUP_DEVS).
    {
        CascadePlanOpts opts;
        opts.host_embd = true;
        opts.rs_lm = true;
        auto p4 = plan_cascade_rsplit({0, 1, 2, 3}, q4_layers, embed_b, head_b,
                                      {mi25_free, mi25_free, mi25_free, mi25_free},
                                      {mi25_tot, mi25_tot, mi25_tot, mi25_tot}, opts);
        CHECK(p4.fits && p4.stages.size() == 4);
        CHECK(p4.stages[0].vocab_loc == CASCADE_N_VOCAB / 4);
        CHECK(p4.stages[3].vocab_off == 3 * (CASCADE_N_VOCAB / 4));
        CHECK(p4.stages[0].state_bytes == uint64_t(CASCADE_N_SSM) * (CASCADE_SSM_LAYER_BYTES / 4u));

        // Duplicate device (2 ranks on one 32 GiB card): divides free VRAM evenly.
        auto pdup = plan_cascade_rsplit({0, 0}, q4_layers, embed_b, head_b, {31600ull * MiB, 31600ull * MiB},
                                        {32 * GiB, 32 * GiB}, opts);
        CHECK(pdup.fits);
        CHECK(pdup.stages[0].free_bytes == 15800ull * MiB);
        CHECK(pdup.stages[1].free_bytes == 15800ull * MiB);
    }

    // Exact per-rank weight override path (matches Cascade::fit_cards under G9_RSPLIT).
    {
        CascadePlanOpts opts;
        opts.host_embd = true;
        opts.rs_lm = true;
        const std::vector<uint64_t> exact_w = {11500ull * MiB, 11460ull * MiB};
        auto pex = plan_cascade_rsplit({0, 1}, q4_layers, embed_b, head_b, {mi25_free, mi25_free},
                                       {mi25_tot, mi25_tot}, opts, exact_w);
        CHECK(pex.fits);
        CHECK(pex.stages[0].weights == exact_w[0]);
        CHECK(pex.stages[1].weights == exact_w[1]);
    }

    // Compare Q8_0 (31.27 GiB raw -> 30.92 GiB GPU) under G9_RSPLIT=0,1 vs pipeline split!
    // Under pipeline split, 23 MoE layers split 12/11 put 15.97 GiB on Stage 0 -> OOM on 2x 16 GiB MI25!
    // Under G9_RSPLIT=0,1 with rotated (960, 896), BOTH cards hold ~15.49 GiB (~480 MiB lighter on bottleneck!)
    // + host_embd + host_bak + rotor4 + tight reserve -> fits right at the 2x 16 GiB MI25 envelope!
    {
        const QuantProfile q8{"Q8_0", 357.0, 357.0, 39.37, 23.72, 1315.73};
        std::vector<CascadeLayerCost> layers;
        uint64_t eb = 0, hb = 0, tw = 0;
        make_quant_profile(q8, layers, eb, hb, tw, CascadeKvType::ROTOR4);
        CascadePlanOpts tight;
        tight.host_embd = true;
        tight.host_state_bak = true;
        tight.rs_lm = true;
        tight.kv_type = CascadeKvType::ROTOR4;
        tight.eff_chunk = CASCADE_TIGHT_CHUNK;
        tight.scratch_bytes = cascade_scratch_bytes(CASCADE_TIGHT_CHUNK);
        tight.reserve_bytes = CASCADE_TIGHT_RESERVE_BYTES;
        auto pipe = plan_cascade_split({0, 1}, {}, layers, eb, hb, {mi25_free, mi25_free}, {mi25_tot, mi25_tot}, tight);
        auto rs = plan_cascade_rsplit({0, 1}, layers, eb, hb, {mi25_free, mi25_free}, {mi25_tot, mi25_tot}, tight);
        const uint64_t pipe_max_w = std::max(pipe.stages[0].weights, pipe.stages[1].weights);
        const uint64_t rs_max_w = std::max(rs.stages[0].weights, rs.stages[1].weights);
        CHECK(rs_max_w + 350ull * MiB < pipe_max_w);
    }
}

int main() {
    test_geometry_and_pattern();
    test_single_card_passthrough();
    test_dual_mi25_balanced();
    test_3_4_8_card_splits();
    test_heterogeneous_vram_and_dup_devs();
    test_explicit_cuts_and_parse_split();
    test_spec_state_tracking();
    test_host_embd_and_quant_profiles();
    test_lowbit_kv_sizing_and_scaling();
    test_env_tight_reserve_and_host_bak();
    test_rotor4_and_q8_cpu_reference_and_verify_parity();
    test_rsplit_quant_alignment_and_slicing();
    test_rsplit_planner_and_vram_balance();

    printf("test_cascade3_plan: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
