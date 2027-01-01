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
    uint64_t sum_w = 0, sum_st = 0, sum_bak = 0, sum_kv = 0;
    int sum_ssm = 0, sum_attn = 0, sum_moe = 0;
    int prev_hi = 0;
    const int S = int(plan.stages.size());
    CHECK(S == int(plan.devs.size()));
    CHECK(int(plan.cuts.size()) == (S > 1 ? S - 1 : 0));

    for (int s = 0; s < S; ++s) {
        const auto &st = plan.stages[s];
        CHECK(st.stage == s);
        CHECK(st.dev == plan.devs[s]);
        CHECK(st.lo == prev_hi);
        CHECK(st.lo < st.hi);
        CHECK(st.has_embed == (s == 0));
        CHECK(st.has_head == (s == S - 1));
        CHECK(st.state_bytes == uint64_t(st.n_ssm) * CASCADE_SSM_LAYER_BYTES);
        CHECK(st.state_bak_bytes == (spec_buffers ? st.state_bytes : 0));
        CHECK(st.kv_per_tok == uint64_t(st.n_attn) * CASCADE_ATTN_KV_PER_TOK);
        if (s > 0)
            CHECK(plan.cuts[s - 1] == st.lo);
        prev_hi = st.hi;
        sum_w += st.weights;
        sum_st += st.state_bytes;
        sum_bak += st.state_bak_bytes;
        sum_kv += st.kv_per_tok;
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
    CHECK(sum_bak == (spec_buffers ? sum_st : 0));
    CHECK(sum_kv == uint64_t(CASCADE_N_ATTN) * CASCADE_ATTN_KV_PER_TOK);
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

int main() {
    test_geometry_and_pattern();
    test_single_card_passthrough();
    test_dual_mi25_balanced();
    test_3_4_8_card_splits();
    test_heterogeneous_vram_and_dup_devs();
    test_explicit_cuts_and_parse_split();
    test_spec_state_tracking();

    printf("test_cascade3_plan: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
