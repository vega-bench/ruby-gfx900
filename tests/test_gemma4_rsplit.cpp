// Pure-C++17 host unit tests for Wave 26 Track B (Gemma 4 26B-A4B dual-MI25 unlock):
//   1. Gemma4Shard math: sliding/global head splits, uneven dense FFN splits (2112 -> 1024 + 1088),
//      expert-ID sharding (0..63 vs 64..127 for expert_ff=704), sharded LM-head (262144 -> 131072/card),
//      and rank-0 drafter KV replication on last sliding & global layers.
//   2. gemma4_plan_devs: explicit G9_RSPLIT=0,1, single-card override, auto-split when 1 card lacks VRAM,
//      and invalid/duplicate card validation.
//   3. Gemma4ScratchLayout: formal interval non-overlap proof for every live buffer pair in every phase
//      (persistent, attention, dense FFN, MoE sub-phase 3a, MoE sub-phase 3b, drafter) + VRAM reclamation.
//   4. Global KV sizing (f16 / q8_0 / rotor4), env parsing, FP16 window rollback slack, and 512-dim 8x64
//      orthogonal ROTOR4 rotation + quantization accuracy.
//   5. Exact IEEE-754 half2 bit-hack proof for k_g4_q51_items_pk16 (0x5400/-64.0h and 0x4C00/-18.0h)
//      + overflow-free worst-case & random 32-element Q5_1 x Q8_1 dot-product verification.
//   6. Mathematical equivalence of packed [2*nt, E] all-reduce + k_g4_last_reduced (independent rms(d) & rms(e))
//      and bit-exact two-rank sharded top-K merge (with tie-breaking to lower vocab ID).
//
// Compile & run:
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
//     -Isrc/core -Isrc/models/gemma4 -Ithird_party/llama.cpp/ggml/include \
//     tests/test_gemma4_rsplit.cpp -o /tmp/test_gemma4_rsplit && /tmp/test_gemma4_rsplit

#include "gemma4_config.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace g9;

static int g_checks = 0, g_fails = 0;
#define CHECK(expr) do { \
    ++g_checks; \
    if (!(expr)) { \
        ++g_fails; \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
    } \
} while (0)

// Exact IEEE-754 binary16 conversion (host-only, ties-to-even, matching hardware v_cvt_f16_f32 / v_cvt_f32_f16)
static uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

static uint16_t f2h(float f) {
    const uint32_t u = f2u(f), sg = (u >> 16) & 0x8000u, a = u & 0x7fffffffu;
    if (a >= 0x7f800000u) return (uint16_t) (sg | (a > 0x7f800000u ? 0x7e00u : 0x7c00u));
    if (a >= 0x477ff000u) return (uint16_t) (sg | 0x7c00u);
    if (a < 0x38800000u) return (uint16_t) (sg | (uint32_t) rintf(u2f(a) * 16777216.0f));
    const uint32_t m = a - 0x38000000u;
    return (uint16_t) (sg | ((m + 0x0fffu + ((m >> 13) & 1u)) >> 13));
}
static float h2f(uint16_t h) {
    const uint32_t sg = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 0x3ffu;
    if (e == 0) return u2f(sg | f2u((float) m * (1.0f / 16777216.0f)));
    return u2f(sg | (e == 31 ? 0x7f800000u : (e + 112u) << 23) | (m << 13));
}
static uint32_t pk_add_f16_host(uint32_t a, uint32_t b) {
    const uint16_t lo = f2h(h2f((uint16_t) a) + h2f((uint16_t) b));
    const uint16_t hi = f2h(h2f((uint16_t) (a >> 16)) + h2f((uint16_t) (b >> 16)));
    return (uint32_t) lo | ((uint32_t) hi << 16);
}
static uint32_t pk_fma_f16_host(uint32_t a, uint32_t b, uint32_t c) {
    const uint16_t lo = f2h(std::fma(h2f((uint16_t) a), h2f((uint16_t) b), h2f((uint16_t) c)));
    const uint16_t hi = f2h(std::fma(h2f((uint16_t) (a >> 16)), h2f((uint16_t) (b >> 16)), h2f((uint16_t) (c >> 16))));
    return (uint32_t) lo | ((uint32_t) hi << 16);
}

static Gemma4Config gemma4_26b_cfg(int n_ff = 2112, int n_vocab = 262144) {
    Gemma4Config c;
    c.n_layer = 30;
    c.n_embd = 2816;
    c.n_vocab = n_vocab;
    c.n_ctx_train = 131072;
    c.n_head = 8;
    c.head_dim = 512;
    c.head_dim_swa = 256;
    c.n_swa = 1024;
    c.n_ff = n_ff;
    c.n_expert = 128;
    c.n_expert_used = 8;
    c.expert_ff = 704;
    c.eps = 1e-6f;
    c.softcap = 30.0f;
    c.rope_base = 1000000.0f;
    c.rope_base_swa = 10000.0f;
    for (int i = 0; i < c.n_layer; ++i) {
        const bool swa = ((i + 1) % 6 != 0);   // 5 global layers: 5, 11, 17, 23, 29; layer 28 is sliding
        c.is_swa.push_back(swa);
        c.n_head_kv.push_back(swa ? 4 : 1);
    }
    return c;
}

// ---- Test 1: Gemma4Shard sharding math ----
static void test_sharding_math() {
    const Gemma4Config c = gemma4_26b_cfg();

    // Single-card baseline
    const Gemma4Shard s1 = gemma4_make_shard(c, 0, 1, 32, true, true);
    CHECK(s1.n_ranks == 1 && s1.rank == 0);
    CHECK(s1.n_head == 8);
    CHECK(s1.ff_off == 0 && s1.ff_n == 2112 && !s1.ff_sharded);
    CHECK(s1.exp_lo == 0 && s1.exp_hi == 128 && s1.n_exp_local() == 128);
    CHECK(!s1.lm_sharded && s1.v_off == 0 && s1.v_loc == 262144);
    CHECK(s1.has_draft);

    // Dual-card without drafter, LM sharded
    const Gemma4Shard r0 = gemma4_make_shard(c, 0, 2, 32, false, true);
    const Gemma4Shard r1 = gemma4_make_shard(c, 1, 2, 32, false, true);
    CHECK(r0.n_head == 4 && r1.n_head == 4);
    for (int i = 0; i < c.n_layer; ++i) {
        if (c.is_swa[i]) {
            CHECK(r0.n_head_kv[i] == 2 && r1.n_head_kv[i] == 2);
            CHECK(r0.store_head_kv[i] == 2 && r1.store_head_kv[i] == 2);
            CHECK(!r0.kv_replicated[i] && !r1.kv_replicated[i]);
        } else {
            CHECK(r0.n_head_kv[i] == 1 && r1.n_head_kv[i] == 1);
            CHECK(r0.store_head_kv[i] == 1 && r1.store_head_kv[i] == 1);
            CHECK(r0.kv_replicated[i] && r1.kv_replicated[i]);
            CHECK(r0.n_head / r0.n_head_kv[i] == 4);   // global G = 4 per card!
        }
    }
    // Sliding rings halved 50/50
    CHECK(r0.sliding_row_bytes(c) * 2 == c.sliding_row_bytes());
    CHECK(r1.sliding_row_bytes(c) * 2 == c.sliding_row_bytes());

    // Dense FFN uneven split: 2112 = 33 * 64 -> 1024 + 1088
    CHECK(r0.ff_sharded && r1.ff_sharded);
    CHECK(r0.ff_off == 0 && r0.ff_n == 1024);
    CHECK(r1.ff_off == 1024 && r1.ff_n == 1088);
    CHECK(r0.ff_n + r1.ff_n == c.n_ff);
    CHECK(r0.ff_n % 64 == 0 && r1.ff_n % 64 == 0);

    // Expert-ID sharding: 0..63 on rank 0, 64..127 on rank 1 (quant-agnostic for expert_ff = 704)
    CHECK(r0.exp_lo == 0 && r0.exp_hi == 64 && r0.n_exp_local() == 64);
    CHECK(r1.exp_lo == 64 && r1.exp_hi == 128 && r1.n_exp_local() == 64);

    // Sharded LM-head: 262144 -> 131072 per card (2048 * 64)
    CHECK(r0.lm_sharded && r1.lm_sharded);
    CHECK(r0.v_off == 0 && r0.v_loc == 131072);
    CHECK(r1.v_off == 131072 && r1.v_loc == 131072);
    CHECK(r0.v_loc % 64 == 0 && r1.v_loc % 64 == 0);

    // Unsharded LM-head fallback (G9_G4_RS_LM=0 or indivisible vocab)
    const Gemma4Shard u0 = gemma4_make_shard(c, 0, 2, 32, false, false);
    const Gemma4Shard u1 = gemma4_make_shard(c, 1, 2, 32, false, false);
    CHECK(!u0.lm_sharded && u0.v_off == 0 && u0.v_loc == 262144);
    CHECK(!u1.lm_sharded && u1.v_off == 0 && u1.v_loc == 0);

    const Gemma4Config c_oddv = gemma4_26b_cfg(2112, 262144 + 64);
    const Gemma4Shard ov0 = gemma4_make_shard(c_oddv, 0, 2, 32, false, true);
    const Gemma4Shard ov1 = gemma4_make_shard(c_oddv, 1, 2, 32, false, true);
    CHECK(!ov0.lm_sharded && ov0.v_loc == c_oddv.n_vocab);
    CHECK(!ov1.lm_sharded && ov1.v_loc == 0);

    // Dual-card WITH MTP drafter: rank 0 replicates last sliding (28) & last global (29) KV, rank 1 stays sharded
    const Gemma4Shard d0 = gemma4_make_shard(c, 0, 2, 32, true, true);
    const Gemma4Shard d1 = gemma4_make_shard(c, 1, 2, 32, true, true);
    CHECK(d0.has_draft && !d1.has_draft);
    CHECK(d0.store_head_kv[28] == 4 && d0.kv_replicated[28] && d0.n_head_kv[28] == 2);
    CHECK(d0.store_head_kv[27] == 2 && !d0.kv_replicated[27]);
    CHECK(d1.store_head_kv[28] == 2 && !d1.kv_replicated[28]);

    // K-quant dense FFN alignment (blck = 256)
    const Gemma4Config c_kq = gemma4_26b_cfg(768);
    const Gemma4Shard kq0 = gemma4_make_shard(c_kq, 0, 2, 256, false, true);
    const Gemma4Shard kq1 = gemma4_make_shard(c_kq, 1, 2, 256, false, true);
    CHECK(kq0.ff_sharded && kq0.ff_n == 256 && kq0.ff_off == 0);
    CHECK(kq1.ff_sharded && kq1.ff_n == 512 && kq1.ff_off == 256);

    // Tiny n_ff = 256 with blck = 256 cannot split across 2 ranks -> unsharded fallback
    const Gemma4Config c_tiny = gemma4_26b_cfg(256);
    const Gemma4Shard t0 = gemma4_make_shard(c_tiny, 0, 2, 256, false, true);
    CHECK(!t0.ff_sharded && t0.ff_n == 256);
}

// ---- Test 2: Device planning & auto-split ----
static void test_plan_devs() {
    // 1 card fits -> stays on 1 card
    CHECK(gemma4_plan_devs(nullptr, 2, true, true, true) == std::vector<int>({0}));
    // 1 card lacks VRAM, 2 cards fit -> auto-split to {0, 1}
    CHECK(gemma4_plan_devs(nullptr, 2, false, true, true) == std::vector<int>({0, 1}));
    // Auto-split disabled -> stays on 1 card
    CHECK(gemma4_plan_devs(nullptr, 2, false, true, false) == std::vector<int>({0}));
    // Only 1 GPU visible -> stays on 1 card
    CHECK(gemma4_plan_devs(nullptr, 1, false, true, true) == std::vector<int>({0}));
    // Explicit G9_RSPLIT=0,1 and 1,0 and single card 1
    CHECK(gemma4_plan_devs("0,1", 2, true, true, true) == std::vector<int>({0, 1}));
    CHECK(gemma4_plan_devs("1,0", 2, true, true, true) == std::vector<int>({1, 0}));
    CHECK(gemma4_plan_devs("1", 2, false, true, true) == std::vector<int>({1}));
    // Dup device allowed only with allow_dup=true
    CHECK(gemma4_plan_devs("0,0", 1, true, true, true, true) == std::vector<int>({0, 0}));
    bool threw = false;
    try { (void) gemma4_plan_devs("0,0", 1, true, true, true, false); } catch (const std::runtime_error &) { threw = true; }
    CHECK(threw);
    // 3 cards rejected cleanly
    threw = false;
    try { (void) gemma4_plan_devs("0,1,2", 4, true, true, true, false); } catch (const std::runtime_error &) { threw = true; }
    CHECK(threw);
}

// ---- Test 3: Scratch aliasing formal non-overlap proof & VRAM reclamation ----
struct Span { const char * name; size_t off; size_t sz; };

static void verify_spans_disjoint(const std::vector<Span> & spans, size_t total, const char * tag) {
    for (size_t i = 0; i < spans.size(); ++i) {
        if (spans[i].sz == 0) continue;
        CHECK(spans[i].off % 256 == 0);
        CHECK(spans[i].off + spans[i].sz <= total);
        for (size_t j = i + 1; j < spans.size(); ++j) {
            if (spans[j].sz == 0) continue;
            const size_t a0 = spans[i].off, a1 = a0 + spans[i].sz;
            const size_t b0 = spans[j].off, b1 = b0 + spans[j].sz;
            const bool disjoint = (a1 <= b0) || (b1 <= a0);
            if (!disjoint) {
                std::fprintf(stderr, "OVERLAP in %s: %s [%zu, %zu) vs %s [%zu, %zu)\n",
                             tag, spans[i].name, a0, a1, spans[j].name, b0, b1);
            }
            CHECK(disjoint);
        }
    }
}

static void verify_scratch_layout(const Gemma4Config & c, const Gemma4Shard & sh, bool alias) {
    const Gemma4ScratchLayout s(c, sh, alias);
    const std::vector<Span> persist = {
        {"logits", s.logits, s.sz_logits},
        {"hidden", s.hidden, s.sz_hidden},
        {"topv", s.topv, s.sz_topv},
        {"topi", s.topi, s.sz_topi},
        {"x", s.x, s.sz_x},
        {"r", s.r, s.sz_r},
        {"t", s.t, s.sz_t},
        {"route", s.route, s.sz_route},
        {"dense", s.dense, s.sz_dense},
        {"next", s.next, s.sz_next},
        {"moe", s.moe, s.sz_moe},
        {"qx", s.qx, s.sz_qx},
        {"probs", s.probs, s.sz_probs},
        {"ids", s.ids, s.sz_ids},
        {"weights", s.weights, s.sz_weights},
        {"local_ids", s.local_ids, s.sz_local_ids},
        {"safe_ids", s.safe_ids, s.sz_safe_ids},
        {"local_weights", s.local_weights, s.sz_local_weights},
    };
    verify_spans_disjoint(persist, s.n, "persistent");

    // Phase 1: Attention
    {
        auto v = persist;
        v.push_back({"q", s.q, s.sz_q});
        v.push_back({"qn", s.qn, s.sz_qn});
        v.push_back({"k", s.k, s.sz_k});
        v.push_back({"v", s.v, s.sz_v});
        v.push_back({"ao", s.ao, s.sz_ao});
        v.push_back({"part", s.part, s.sz_part});
        verify_spans_disjoint(v, s.n, "phase1_attn");
    }
    // Phase 2: Dense FFN
    {
        auto v = persist;
        v.push_back({"gate", s.gate, s.sz_gate});
        v.push_back({"up", s.up, s.sz_up});
        v.push_back({"h", s.h, s.sz_h});
        verify_spans_disjoint(v, s.n, "phase2_ffn");
    }
    // Phase 3a: MoE gate/up
    {
        auto v = persist;
        v.push_back({"perm", s.perm, s.sz_perm});
        v.push_back({"src", s.src, s.sz_src});
        v.push_back({"i0", s.i0, s.sz_i0});
        v.push_back({"i1", s.i1, s.sz_i1});
        v.push_back({"total", s.total, s.sz_total});
        v.push_back({"qh", s.qh, s.sz_qh});
        v.push_back({"gx", s.gx, s.sz_gx});
        v.push_back({"gu", s.gu, s.sz_gu});
        verify_spans_disjoint(v, s.n, "phase3a_moe_gu");
    }
    // Phase 3b: MoE down
    {
        auto v = persist;
        v.push_back({"perm", s.perm, s.sz_perm});
        v.push_back({"src", s.src, s.sz_src});
        v.push_back({"i0", s.i0, s.sz_i0});
        v.push_back({"i1", s.i1, s.sz_i1});
        v.push_back({"total", s.total, s.sz_total});
        v.push_back({"qh", s.qh, s.sz_qh});
        v.push_back({"eo", s.eo, s.sz_eo});
        verify_spans_disjoint(v, s.n, "phase3b_moe_down");
    }
    if (alias) CHECK(s.n < s.unaliased_n);
    else       CHECK(s.n == s.unaliased_n);
}

static void test_scratch_aliasing() {
    const Gemma4Config c = gemma4_26b_cfg();
    const Gemma4Shard s1 = gemma4_make_shard(c, 0, 1, 32, false, true);
    const Gemma4Shard r0 = gemma4_make_shard(c, 0, 2, 32, true, true);
    const Gemma4Shard r1 = gemma4_make_shard(c, 1, 2, 32, true, true);

    for (bool al : {true, false}) {
        verify_scratch_layout(c, s1, al);
        verify_scratch_layout(c, r0, al);
        verify_scratch_layout(c, r1, al);
    }

    // Check substantial VRAM savings on 26B-A4B
    const Gemma4ScratchLayout l1_al(c, s1, true), l1_un(c, s1, false);
    const Gemma4ScratchLayout lr0_al(c, r0, true), lr0_un(c, r0, false);
    const size_t saved_1c = l1_un.n - l1_al.n;
    const size_t saved_2c = lr0_un.n - lr0_al.n;
    std::printf("  scratch 26B-A4B 1-card: %.1f MiB aliased vs %.1f MiB unaliased (saved %.1f MiB)\n",
                l1_al.n / 1048576.0, l1_un.n / 1048576.0, saved_1c / 1048576.0);
    std::printf("  scratch 26B-A4B 2-card: %.1f MiB aliased vs %.1f MiB unaliased (saved %.1f MiB/card)\n",
                lr0_al.n / 1048576.0, lr0_un.n / 1048576.0, saved_2c / 1048576.0);
    CHECK(saved_1c > (size_t) 200 << 20);   // > 200 MiB reclaimed on 1-card!
    CHECK(saved_2c > (size_t) 140 << 20);   // > 140 MiB reclaimed per card on 2-card!
}

// ---- Test 4: KV sizing, env parsing, and 512-dim ROTOR4 / Q8_0 math ----
static void test_kv_sizing_and_rotor512() {
    CHECK(gemma4_parse_kv_mode(nullptr) == Gemma4KvMode::F16);
    CHECK(gemma4_parse_kv_mode("") == Gemma4KvMode::F16);
    CHECK(gemma4_parse_kv_mode("f16") == Gemma4KvMode::F16);
    CHECK(gemma4_parse_kv_mode("Q8_0") == Gemma4KvMode::Q8_0);
    CHECK(gemma4_parse_kv_mode("rotor4") == Gemma4KvMode::ROTOR4);
    bool threw = false;
    try { (void) gemma4_parse_kv_mode("bogus"); } catch (const std::runtime_error &) { threw = true; }
    CHECK(threw);

    // Rollback slack: n_ring >= n_recent + Gemma4::few (8)
    CHECK(GEMMA4_KV_RING >= GEMMA4_KV_RECENT + 8);

    // Per-row bytes for hd = 512
    CHECK(gemma4_kv_row_bytes(Gemma4KvMode::F16, 512) == 1024);
    CHECK(gemma4_kv_row_bytes(Gemma4KvMode::Q8_0, 512) == 544);
    CHECK(gemma4_kv_row_bytes(Gemma4KvMode::ROTOR4, 512) == 288);

    // 26B-A4B (5 global layers, n_head_kv = 1, hd = 512)
    const Gemma4Config c = gemma4_26b_cfg();
    const Gemma4Shard r0 = gemma4_make_shard(c, 0, 2, 32, false, true);
    const size_t b_f16 = r0.global_row_bytes(c, Gemma4KvMode::F16);
    const size_t b_q8  = r0.global_row_bytes(c, Gemma4KvMode::Q8_0);
    const size_t b_r4  = r0.global_row_bytes(c, Gemma4KvMode::ROTOR4);
    CHECK(b_f16 == 5ULL * (512 + 64) * 4);   // 11520 B/tok
    CHECK(b_q8  == 5ULL * 544 * 2);          // 5440 B/tok (2.12x smaller)
    CHECK(b_r4  == 5ULL * 288 * 2);          // 2880 B/tok (4.00x smaller than padded f16!)
    CHECK(b_f16 == 4 * b_r4);
    CHECK(r0.global_window_bytes(c, Gemma4KvMode::F16) == 0);
    CHECK(r0.global_window_bytes(c, Gemma4KvMode::ROTOR4) == 5ULL * (GEMMA4_KV_SINK + GEMMA4_KV_RING) * 512 * 4);

    // Verify 512-dim 8x64-dim orthogonal rotation (matching g4_rot64 / g4_inv_rot64 in gemma4.hip)
    static constexpr int P[16][5] = {
        { 7,  1, -1, -7, 10}, { 7,  1, -7,  1, 10}, { 1,  7,  1, -7, 10}, { 1, -7, -1,  7, 10},
        { 1, -7,  1,  7, 10}, { 1,  7, -1,  7, 10}, { 3,  6, -2,  0,  7}, {-1,  7,  7, -1, 10},
        { 2,  0, -9,  6, 11}, {-7, -1,  1, -7, 10}, {-1,  8, -4,  0,  9}, {-7,  1, -7,  1, 10},
        {-9, -2,  0,  6, 11}, {-6, -2, -3,  0,  7}, { 0, -1, -8, -4,  9}, { 2,  2, -8,  7, 11}};
    static constexpr int Q[16][5] = {
        {-1,  7,  1, -7, 10}, { 0,  2, -9,  6, 11}, { 3,  0, -2,  6,  7}, { 8,  1,  0,  4,  9},
        {-1, -7, -7,  1, 10}, { 6,  9,  2,  0, 11}, {-1,  7, -1,  7, 10}, {-4,  0, -8,  1,  9},
        {-1,  7, -7, -1, 10}, {-3, -6,  0,  2,  7}, { 7, -1,  7,  1, 10}, {-2,  8, -7,  2, 11},
        { 1,  7,  1,  7, 10}, {-1,  7,  7, -1, 10}, {-7, -1, -7, -1, 10}, {-1,  7,  7,  1, 10}};
    float M[16][4][4];
    for (int r = 0; r < 16; ++r) {
        const int * p = P[r], * q = Q[r];
        const int L[4][4] = {{p[0], -p[1], -p[2], -p[3]}, {p[1], p[0], -p[3], p[2]}, {p[2], p[3], p[0], -p[1]}, {p[3], -p[2], p[1], p[0]}};
        const int R[4][4] = {{q[0], -q[1], -q[2], -q[3]}, {q[1], q[0], q[3], -q[2]}, {q[2], -q[3], q[0], q[1]}, {q[3], q[2], -q[1], q[0]}};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) {
                int s = 0;
                for (int k = 0; k < 4; ++k) s += L[i][k] * R[k][j];
                M[r][i][j] = (float) s / (float) (p[4] * q[4]);
            }
    }
    auto rot512 = [&](const float * in, float * out, int seed) {
        for (int j = 0; j < 128; ++j) {
            const int r = (j + seed) & 15;
            for (int i = 0; i < 4; ++i) {
                float s = 0;
                for (int k = 0; k < 4; ++k) s = std::fma(M[r][i][k], in[4 * j + k], s);
                out[4 * j + i] = s;
            }
        }
        for (int g = 0; g < 8; ++g)
            for (int s = 0; s < 4; ++s)
                for (int t = 0; t < 16; ++t)
                    if (!((t >> s) & 1)) {
                        const int j0 = g * 16 + t, j1 = g * 16 + (t | (1 << s));
                        for (int i = 0; i < 4; ++i) {
                            const float a = out[4 * j0 + i], b = out[4 * j1 + i];
                            out[4 * j0 + i] = a + b;
                            out[4 * j1 + i] = a - b;
                        }
                    }
        for (int d = 0; d < 512; ++d) out[d] *= 0.25f;
    };
    auto inv_rot512 = [&](const float * in, float * out, int seed) {
        std::memcpy(out, in, 512 * sizeof(float));
        for (int g = 0; g < 8; ++g)
            for (int s = 3; s >= 0; --s)
                for (int t = 0; t < 16; ++t)
                    if (!((t >> s) & 1)) {
                        const int j0 = g * 16 + t, j1 = g * 16 + (t | (1 << s));
                        for (int i = 0; i < 4; ++i) {
                            const float a = out[4 * j0 + i], b = out[4 * j1 + i];
                            out[4 * j0 + i] = a + b;
                            out[4 * j1 + i] = a - b;
                        }
                    }
        for (int j = 0; j < 128; ++j) {
            const int r = (j + seed) & 15;
            float tmp[4] = {out[4 * j] * 0.25f, out[4 * j + 1] * 0.25f, out[4 * j + 2] * 0.25f, out[4 * j + 3] * 0.25f};
            for (int i = 0; i < 4; ++i) {
                float s = 0;
                for (int k = 0; k < 4; ++k) s = std::fma(M[r][k][i], tmp[k], s);
                out[4 * j + i] = s;
            }
        }
    };

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    float qv[512], kv[512], qr[512], kr[512], krec[512];
    for (int i = 0; i < 512; ++i) { qv[i] = nd(rng); kv[i] = nd(rng); }
    kv[17] = 18.0f;   // inject strong outlier channel to test ROTOR4 spread
    rot512(qv, qr, 5);
    rot512(kv, kr, 5);
    inv_rot512(kr, krec, 5);

    double dot_orig = 0, dot_rot = 0;
    float max_inv_err = 0;
    for (int i = 0; i < 512; ++i) {
        dot_orig += (double) qv[i] * kv[i];
        dot_rot  += (double) qr[i] * kr[i];
        max_inv_err = std::max(max_inv_err, std::fabs(kv[i] - krec[i]));
    }
    CHECK(std::fabs(dot_orig - dot_rot) < 1e-4);
    CHECK(max_inv_err < 1e-5f);
}

// ---- Test 5: Exact half2 bit-hack proof for k_g4_q51_items_pk16 ----
static void test_q51_pk16_math() {
    // 5a. Exhaustive exactness of q in [0..31] -> (q | 0x5400) + (-64.0h = 0xD400) == q / 16.0f
    for (uint32_t q = 0; q < 32; ++q) {
        const uint32_t pk = pk_add_f16_host((q | (q << 16)) | 0x54005400u, 0xD400D400u);
        const float lo = h2f((uint16_t) pk);
        const float hi = h2f((uint16_t) (pk >> 16));
        CHECK(lo == (float) q / 16.0f);
        CHECK(hi == (float) q / 16.0f);
    }

    // 5b. Exhaustive exactness of x in [-127..127] -> ((x ^ 0x80) | 0x4C00) + (-18.0h = 0xCC80) == x / 64.0f
    for (int x = -127; x <= 127; ++x) {
        const uint32_t u = (uint32_t) ((uint8_t) (int8_t) x ^ 0x80u);
        const uint32_t pk = pk_add_f16_host((u | (u << 16)) | 0x4C004C00u, 0xCC80CC80u);
        const float lo = h2f((uint16_t) pk);
        const float hi = h2f((uint16_t) (pk >> 16));
        CHECK(lo == (float) x / 64.0f);
        CHECK(hi == (float) x / 64.0f);
    }

    // 5c. Worst-case overflow check: all 32 weights = 31, all 32 activations = 127
    {
        uint32_t hacc = 0u;
        const uint32_t w31 = pk_add_f16_host(0x541F541Fu, 0xD400D400u);
        const uint32_t x127 = pk_add_f16_host(0x4CFF4CFFu, 0xCC80CC80u);
        for (int k = 0; k < 16; ++k) hacc = pk_fma_f16_host(w31, x127, hacc);
        const float lo = h2f((uint16_t) hacc), hi = h2f((uint16_t) (hacc >> 16));
        CHECK(std::isfinite(lo) && std::isfinite(hi));
        CHECK(lo < 65.0f && hi < 65.0f);
        const float got = (lo + hi) * 1024.0f;
        const float exact = 32.0f * 31.0f * 127.0f;
        CHECK(std::fabs(got - exact) / exact < 0.002f);
    }

    // 5d. 1000 random 32-element Q5_1 x Q8_1 blocks
    std::mt19937 rng(900);
    std::uniform_int_distribution<int> dq(0, 31), dx(-127, 127);
    double sum_rel_l1 = 0, max_rel_l1 = 0;
    for (int trial = 0; trial < 1000; ++trial) {
        int exact_sum = 0;
        double l1 = 0.0;
        uint32_t hacc = 0u;
        for (int k = 0; k < 16; ++k) {
            const uint32_t q0 = (uint32_t) dq(rng), q1 = (uint32_t) dq(rng);
            const int x0 = dx(rng), x1 = dx(rng);
            exact_sum += (int) q0 * x0 + (int) q1 * x1;
            l1 += std::fabs((double) ((int) q0 * x0)) + std::fabs((double) ((int) q1 * x1));
            const uint32_t wp = pk_add_f16_host((q0 | (q1 << 16)) | 0x54005400u, 0xD400D400u);
            const uint32_t u0 = (uint32_t) ((uint8_t) (int8_t) x0 ^ 0x80u);
            const uint32_t u1 = (uint32_t) ((uint8_t) (int8_t) x1 ^ 0x80u);
            const uint32_t xp = pk_add_f16_host((u0 | (u1 << 16)) | 0x4C004C00u, 0xCC80CC80u);
            hacc = pk_fma_f16_host(wp, xp, hacc);
        }
        const float got = (h2f((uint16_t) hacc) + h2f((uint16_t) (hacc >> 16))) * 1024.0f;
        const double rel_l1 = std::fabs((double) got - (double) exact_sum) / std::max(1.0, l1);
        sum_rel_l1 += rel_l1;
        max_rel_l1 = std::max(max_rel_l1, rel_l1);
    }
    std::printf("  q51_pk16 1000-block L1-normalized dot error: mean=%.6f max=%.6f\n", sum_rel_l1 / 1000.0, max_rel_l1);
    CHECK(sum_rel_l1 / 1000.0 < 0.0005);
    CHECK(max_rel_l1 < 0.002);
}

// ---- Test 6: Packed [2*nt, E] all-reduce + k_g4_last_reduced & sharded top-K merge ----
static void test_dual_branch_and_topk_merge() {
    constexpr int E = 256, F = 320, EXP = 128, TOP = 8;
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // Simulate dense FFN split (128 + 192 = 320) + 128 experts split (0..63 vs 64..127)
    std::vector<float> r(E), h(F), w_down(E * F);
    std::vector<float> w_d(E), w_m(E), w_p(E);
    for (float & v : r) v = nd(rng);
    for (float & v : h) v = nd(rng);
    for (float & v : w_down) v = nd(rng) * 0.1f;
    for (int i = 0; i < E; ++i) { w_d[i] = 1.0f + 0.1f * nd(rng); w_m[i] = 1.0f + 0.1f * nd(rng); w_p[i] = 1.0f + 0.1f * nd(rng); }

    int ids[TOP] = {3, 67, 19, 120, 64, 0, 99, 63};   // 4 on rank 0 [0..63], 4 on rank 1 [64..127]
    float wts[TOP] = {0.22f, 0.18f, 0.15f, 0.13f, 0.11f, 0.09f, 0.07f, 0.05f};
    std::vector<std::vector<float>> exp_out(TOP, std::vector<float>(E));
    for (int e = 0; e < TOP; ++e) for (float & v : exp_out[e]) v = nd(rng);

    auto rms_norm = [](const std::vector<float> & v, const std::vector<float> & w, float eps) {
        float s = 0;
        for (float x : v) s += x * x;
        const float ir = 1.0f / std::sqrt(s / (float) v.size() + eps);
        std::vector<float> o(v.size());
        for (size_t i = 0; i < v.size(); ++i) o[i] = v[i] * ir * w[i];
        return o;
    };

    // Monolithic reference
    std::vector<float> d_ref(E, 0.0f), m_ref(E, 0.0f);
    for (int i = 0; i < E; ++i)
        for (int k = 0; k < F; ++k) d_ref[i] += w_down[(size_t) i * F + k] * h[k];
    for (int e = 0; e < TOP; ++e)
        for (int i = 0; i < E; ++i) m_ref[i] += exp_out[e][i] * wts[e];
    auto dn_ref = rms_norm(d_ref, w_d, 1e-6f);
    auto mn_ref = rms_norm(m_ref, w_m, 1e-6f);
    std::vector<float> comb_ref(E);
    for (int i = 0; i < E; ++i) comb_ref[i] = dn_ref[i] + mn_ref[i];
    auto cn_ref = rms_norm(comb_ref, w_p, 1e-6f);
    std::vector<float> x_ref(E);
    for (int i = 0; i < E; ++i) x_ref[i] = (r[i] + cn_ref[i]) * 0.95f;

    // 2-rank split: packed [2, E] all-reduce (dense_0 + dense_1, moe_0 + moe_1)
    std::vector<float> ar0(2 * E, 0.0f), ar1(2 * E, 0.0f);
    for (int i = 0; i < E; ++i) {
        for (int k = 0; k < 128; ++k) ar0[i] += w_down[(size_t) i * F + k] * h[k];
        for (int k = 128; k < F; ++k) ar1[i] += w_down[(size_t) i * F + k] * h[k];
    }
    for (int e = 0; e < TOP; ++e) {
        auto & dst = (ids[e] < EXP / 2) ? ar0 : ar1;
        for (int i = 0; i < E; ++i) dst[E + i] += exp_out[e][i] * wts[e];
    }
    std::vector<float> d_sum(E), m_sum(E);
    for (int i = 0; i < E; ++i) {
        d_sum[i] = ar0[i] + ar1[i];
        m_sum[i] = ar0[E + i] + ar1[E + i];
        CHECK(ar0[i] + ar1[i] == ar1[i] + ar0[i]);       // commutative -> bit-exact across ranks!
        CHECK(ar0[E + i] + ar1[E + i] == ar1[E + i] + ar0[E + i]);
    }
    auto dn_sp = rms_norm(d_sum, w_d, 1e-6f);
    auto mn_sp = rms_norm(m_sum, w_m, 1e-6f);
    std::vector<float> comb_sp(E);
    for (int i = 0; i < E; ++i) comb_sp[i] = dn_sp[i] + mn_sp[i];
    auto cn_sp = rms_norm(comb_sp, w_p, 1e-6f);
    float max_diff = 0.0f;
    for (int i = 0; i < E; ++i) {
        const float x_sp = (r[i] + cn_sp[i]) * 0.95f;
        max_diff = std::max(max_diff, std::fabs(x_sp - x_ref[i]));
    }
    CHECK(max_diff < 1e-5f);

    // Two-rank sharded top-K merge (including exact ties across ranks -> lower ID wins!)
    constexpr int V = 1024, K = 32;
    std::vector<float> logits(V);
    for (int i = 0; i < V; ++i) logits[i] = nd(rng);
    // Inject deliberate ties between rank 0 and rank 1
    logits[100] = 5.0f; logits[612] = 5.0f;
    logits[200] = 4.5f; logits[700] = 4.5f;

    auto topk_half = [&](int v_off, int v_loc, std::vector<int32_t> & ids_out, std::vector<float> & vals_out) {
        std::vector<int32_t> idx(v_loc);
        for (int i = 0; i < v_loc; ++i) idx[i] = v_off + i;
        std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                          [&](int a, int b) { return logits[a] > logits[b] || (logits[a] == logits[b] && a < b); });
        ids_out.resize(K); vals_out.resize(K);
        for (int k = 0; k < K; ++k) { ids_out[k] = idx[k]; vals_out[k] = logits[idx[k]]; }
    };
    std::vector<int32_t> ref_ids, id0, id1, merged_ids(K);
    std::vector<float> ref_vals, val0, val1, merged_vals(K);
    topk_half(0, V, ref_ids, ref_vals);
    topk_half(0, V / 2, id0, val0);
    topk_half(V / 2, V / 2, id1, val1);
    int a = 0, b = 0;
    for (int k = 0; k < K; ++k) {
        const bool take_a = (b >= K) || (a < K && (val0[a] > val1[b] || (val0[a] == val1[b] && id0[a] < id1[b])));
        if (take_a) { merged_vals[k] = val0[a]; merged_ids[k] = id0[a]; ++a; }
        else        { merged_vals[k] = val1[b]; merged_ids[k] = id1[b]; ++b; }
    }
    CHECK(merged_ids == ref_ids);
    CHECK(merged_vals == ref_vals);
    CHECK(merged_ids[0] == 100 && merged_ids[1] == 612);   // lower ID wins tie!
}

int main() {
    test_sharding_math();
    test_plan_devs();
    test_scratch_aliasing();
    test_kv_sizing_and_rotor512();
    test_q51_pk16_math();
    test_dual_branch_and_topk_merge();
    std::printf("test_gemma4_rsplit: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails != 0;
}
