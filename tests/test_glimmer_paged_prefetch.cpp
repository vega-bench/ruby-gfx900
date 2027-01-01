// Standalone host unit tests for Wave 24 Track C:
//   1. G9_GL_HOST_PREFETCH / G9_GL_HOST_PREFETCH_SLOTS / G9_GL_HOST_PREFETCH_LEAD env parsing & validation
//   2. Host-prefetch ring schedule planner (1-slot & 2-slot ping-pong, lead-layer calculation, VRAM budget gating,
//      downgrade 2 -> 1 -> graceful GTT fallback, multi-layer pipelining hazard & overlap simulation across passes)
//   3. G9_GL_KV_PAGED / G9_GL_KV_PAGES env parsing, pool sizing (4-8 slots sharing 64K prefix in 1x VRAM)
//   4. Paged KV address translation (`phys_row = (ptbl[pos >> 6] << 6) | (pos & 63)`) & 64-token tile uniformity
//   5. End-to-end Paged CoW Global KV simulator backed by g9::KvBlockArena vs Linear KV reference:
//      - CoW page copy triggers on shared partial-page mutation vs 0-copy on 64-token page boundary
//      - Prefix-hash matching & deduplication (full and incremental commits)
//      - O(1) multi-slot fork across 4-8 concurrent slots
//      - Speculative rollback (`commit`, `set_n_past`, and branching `commit_tree` via `gl_compact_plan_paged`)
//      - Clean LRU prefix caching, instant re-attach, and LRU eviction under pool pressure
//      - Byte-for-byte equivalence with linear KV across f16 (256 B), q8_0 (136 B), and rotor4 (72 B) row strides
//
// Build & run on macOS or Linux (no GPU / HIP required):
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -Isrc/core -Isrc/models/muse-glimmer tests/test_glimmer_paged_prefetch.cpp -o /tmp/test_glimmer_paged_prefetch && /tmp/test_glimmer_paged_prefetch
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -Isrc/core -Isrc/models/muse-glimmer tests/test_glimmer_paged_prefetch.cpp -o /tmp/test_glimmer_paged_prefetch_san && /tmp/test_glimmer_paged_prefetch_san
#define G9_GL_TREE_HEADER_ONLY
#include "glimmer.h"
#include "kv_arena.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace g9;

static int g_pass = 0, g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); } \
} while (0)

// ------------------------------------------------------------------ 1. Host-prefetch env parsing & planner
static void test_host_prefetch_env_and_planner() {
    // Env parsing: G9_GL_HOST_PREFETCH
    CHECK(!gl_parse_host_prefetch(nullptr), "G9_GL_HOST_PREFETCH unset -> false");
    CHECK(!gl_parse_host_prefetch(""), "G9_GL_HOST_PREFETCH empty -> false");
    CHECK(!gl_parse_host_prefetch("0"), "G9_GL_HOST_PREFETCH=0 -> false");
    CHECK(gl_parse_host_prefetch("1"), "G9_GL_HOST_PREFETCH=1 -> true");
    for (const char * bad : {"2", "-1", "true", "yes", "on", "abc"}) {
        bool threw = false;
        try { (void) gl_parse_host_prefetch(bad); } catch (const std::runtime_error &) { threw = true; }
        CHECK(threw, "invalid G9_GL_HOST_PREFETCH throws runtime_error");
    }

    // Env parsing: G9_GL_HOST_PREFETCH_SLOTS
    CHECK(gl_parse_host_prefetch_slots(nullptr) == 0, "G9_GL_HOST_PREFETCH_SLOTS unset -> auto (0)");
    CHECK(gl_parse_host_prefetch_slots("") == 0, "G9_GL_HOST_PREFETCH_SLOTS empty -> auto (0)");
    CHECK(gl_parse_host_prefetch_slots("auto") == 0, "G9_GL_HOST_PREFETCH_SLOTS=auto -> 0");
    CHECK(gl_parse_host_prefetch_slots("0") == 0, "G9_GL_HOST_PREFETCH_SLOTS=0 -> 0");
    CHECK(gl_parse_host_prefetch_slots("1") == 1, "G9_GL_HOST_PREFETCH_SLOTS=1 -> 1");
    CHECK(gl_parse_host_prefetch_slots("2") == 2, "G9_GL_HOST_PREFETCH_SLOTS=2 -> 2");
    for (const char * bad : {"3", "-1", "4", "two", "AUTO"}) {
        bool threw = false;
        try { (void) gl_parse_host_prefetch_slots(bad); } catch (const std::runtime_error &) { threw = true; }
        CHECK(threw, "invalid G9_GL_HOST_PREFETCH_SLOTS throws runtime_error");
    }

    // Env parsing: G9_GL_HOST_PREFETCH_LEAD
    CHECK(gl_parse_host_prefetch_lead(nullptr) == 0, "G9_GL_HOST_PREFETCH_LEAD unset -> auto (0)");
    CHECK(gl_parse_host_prefetch_lead("auto") == 0, "G9_GL_HOST_PREFETCH_LEAD=auto -> 0");
    CHECK(gl_parse_host_prefetch_lead("0") == 0, "G9_GL_HOST_PREFETCH_LEAD=0 -> 0");
    CHECK(gl_parse_host_prefetch_lead("12") == 12, "G9_GL_HOST_PREFETCH_LEAD=12 -> 12");
    for (const char * bad : {"-1", "abc", "12x", " 4"}) {
        bool threw = false;
        try { (void) gl_parse_host_prefetch_lead(bad); } catch (const std::runtime_error &) { threw = true; }
        CHECK(threw, "invalid G9_GL_HOST_PREFETCH_LEAD throws runtime_error");
    }

    // Muse Glimmer 1.5 30B Q4_K_M: 52 layers, 213.9 MiB/layer (~224,256,000 B)
    constexpr int L = 52;
    constexpr size_t MiB = 1024ull * 1024ull;
    constexpr size_t LAYER_B = 224256000ull;   // ~213.87 MiB
    constexpr size_t HEADROOM = 64ull * MiB;

    // Disabled or host_layers == 0 -> inactive, not fallback_oom
    {
        auto p0 = gl_plan_host_prefetch(GlHostPrefetchSpec{false, 0, 0}, L, 2, LAYER_B, 2048 * MiB, HEADROOM);
        CHECK(!p0.active && !p0.fallback_oom && p0.n_slots == 0, "disabled prefetch is inactive");
        auto p1 = gl_plan_host_prefetch(GlHostPrefetchSpec{true, 0, 0}, L, 0, LAYER_B, 2048 * MiB, HEADROOM);
        CHECK(!p1.active && !p1.fallback_oom && p1.n_slots == 0, "host_layers=0 prefetch is inactive");
    }

    // 2 host layers, ample VRAM (600 MiB free -> usable 536 MiB >= 2 * 213.9 MiB): auto picks 2-slot ping-pong
    {
        auto p = gl_plan_host_prefetch(GlHostPrefetchSpec{true, 0, 0}, L, 2, LAYER_B, 600 * MiB, HEADROOM);
        CHECK(p.active && !p.fallback_oom, "2-slot ping-pong active");
        CHECK(p.n_slots == 2, "auto selects 2 staging slots for 2 host layers");
        CHECK(p.first_host == 50, "first_host == 50");
        CHECK(p.trigger_layer == 0 && p.lead_layers == 50, "auto lead starts at layer 0 (50 lead layers)");
        CHECK(p.slot_bytes == LAYER_B && p.total_vram_bytes == 2 * LAYER_B, "staging VRAM bytes exact");
        CHECK(p.slot_for(50) == 0 && p.slot_for(51) == 1, "layer 50 -> slot 0, layer 51 -> slot 1");
        CHECK(p.slot_for(49) == -1, "HBM2 layer 49 has slot -1");
        CHECK(p.next_after(50, L) == -1 && p.next_after(51, L) == -1, "no further host layers after 50/51 with 2 slots");
    }

    // 1 host layer, ample VRAM: clamps n_slots to 1 (never wastes a 2nd unused slot)
    {
        auto p = gl_plan_host_prefetch(GlHostPrefetchSpec{true, 2, 0}, L, 1, LAYER_B, 1024 * MiB, HEADROOM);
        CHECK(p.active && p.n_slots == 1 && p.first_host == 51, "clamps requested 2 slots to host_layers=1");
        CHECK(p.total_vram_bytes == LAYER_B, "only allocates 1 slot when host_layers=1");
    }

    // Tight VRAM: 350 MiB free -> usable 286 MiB >= 1 * 213.9 MiB but < 2 * 213.9 MiB -> auto downgrades to 1 slot
    {
        auto p = gl_plan_host_prefetch(GlHostPrefetchSpec{true, 2, 0}, L, 2, LAYER_B, 350 * MiB, HEADROOM);
        CHECK(p.active && !p.fallback_oom && p.n_slots == 1, "VRAM gate downgrades 2 -> 1 slot cleanly");
        CHECK(p.slot_for(50) == 0 && p.slot_for(51) == 0, "both layers reuse slot 0 in 1-slot mode");
        CHECK(p.next_after(50, L) == 51 && p.next_after(51, L) == -1, "layer 50 triggers prefetch of layer 51");
    }

    // Very tight VRAM: 250 MiB free -> usable 186 MiB < 213.9 MiB -> graceful fallback to direct GTT
    {
        auto p = gl_plan_host_prefetch(GlHostPrefetchSpec{true, 0, 0}, L, 2, LAYER_B, 250 * MiB, HEADROOM);
        CHECK(!p.active && p.fallback_oom && p.n_slots == 0 && p.total_vram_bytes == 0, "graceful fallback when VRAM < 1 slot + headroom");
    }

    // Explicit lead = 8 layers before first_host = 42 -> trigger_layer = 34
    {
        auto p = gl_plan_host_prefetch(GlHostPrefetchSpec{true, 2, 8}, L, 10, LAYER_B, 1024 * MiB, HEADROOM);
        CHECK(p.active && p.n_slots == 2 && p.first_host == 42, "10 host layers, 2-slot ping-pong");
        CHECK(p.trigger_layer == 34 && p.lead_layers == 8, "explicit lead=8 -> trigger_layer=34");
        CHECK(p.next_after(42, L) == 44 && p.next_after(43, L) == 45 && p.next_after(50, L) == -1, "ping-pong pipelining indices exact");
    }

    // Explicit lead > first_host clamps trigger_layer to 0
    {
        auto p = gl_plan_host_prefetch(GlHostPrefetchSpec{true, 1, 100}, L, 48, LAYER_B, 1024 * MiB, HEADROOM);
        CHECK(p.active && p.first_host == 4 && p.trigger_layer == 0 && p.lead_layers == 4, "lead > first_host clamps trigger_layer to 0");
    }
}

// ------------------------------------------------------------------ 2. Host-prefetch multi-pass ring & overlap simulator
static void test_host_prefetch_pipeline_simulation() {
    constexpr int L = 52;
    constexpr size_t MiB = 1024ull * 1024ull;
    constexpr size_t LAYER_B = 224256000ull;

    // Simulate GPU compute stream (st_) and async DMA stream (copy_st_) timelines & slot contents across 4 passes
    auto simulate = [&](int host_layers, int req_slots, int req_lead, double hbm_layer_ms, double pcie_dma_ms) -> double {
        const auto plan = gl_plan_host_prefetch(GlHostPrefetchSpec{true, req_slots, req_lead}, L, host_layers, LAYER_B, 2048 * MiB);
        CHECK(plan.active, "simulation plan active");

        // Per-slot state: which layer was last DMA'd into slot s, ready time, and done time
        int slot_layer[2] = {-1, -1};
        double ready_ms[2] = {0.0, 0.0};
        double done_ms[2] = {0.0, 0.0};
        double copy_t = 0.0;
        double st_t = 0.0;
        double total_stall_ms = 0.0;

        auto enqueue_dma = [&](int il) {
            const int s = plan.slot_for(il);
            // copy_st_ waits on done_ev_[s] (strict hazard check: slot cannot be overwritten before st_ finishes consuming it!)
            copy_t = std::max(copy_t, done_ms[s]);
            copy_t += pcie_dma_ms;
            slot_layer[s] = il;
            ready_ms[s] = copy_t;
        };

        constexpr int PASSES = 4;
        for (int pass = 0; pass < PASSES; ++pass) {
            int host_consumed = 0;
            for (int il = 0; il < L; ++il) {
                if (il == plan.trigger_layer) {
                    const int init_n = std::min(plan.n_slots, L - plan.first_host);
                    for (int s = 0; s < init_n; ++s) enqueue_dma(plan.first_host + s);
                }
                // Attention runs in HBM2 (~35% of layer time)
                st_t += hbm_layer_ms * 0.35;
                if (il >= plan.first_host) {
                    const int s = plan.slot_for(il);
                    // Verify exact layer is resident in slot s (bit-exact weight binding!)
                    CHECK(slot_layer[s] == il, "staged slot holds exact offloaded layer before FFN");
                    if (ready_ms[s] > st_t) total_stall_ms += (ready_ms[s] - st_t);
                    st_t = std::max(st_t, ready_ms[s]);
                    // FFN runs at full 484 GB/s HBM2 speed (~65% of layer time)
                    st_t += hbm_layer_ms * 0.65;
                    done_ms[s] = st_t;
                    ++host_consumed;
                    const int nx = plan.next_after(il, L);
                    if (nx >= 0) enqueue_dma(nx);
                } else {
                    st_t += hbm_layer_ms * 0.65;
                }
            }
            CHECK(host_consumed == host_layers, "every offloaded layer consumed exactly once per pass");
            // LM head + host embedding overhead (~2 ms)
            st_t += 2.0;
        }
        return total_stall_ms / (double) PASSES;
    };

    // 1x 16 GiB MI25 Muse Glimmer 30B: 50 HBM2 layers * 0.85 ms = 42.5 ms; 2 host layers * 15.8 ms DMA = 31.6 ms
    const double stall_2slot = simulate(2, 2, 0, 0.85, 15.8);
    CHECK(stall_2slot == 0.0, "2 host layers + 2-slot ping-pong achieves 0.0 ms PCIe stall (31.6 ms DMA hidden behind 42.5 ms HBM2)");

    // 2 host layers + 1-slot ring: layer 50 = 0 ms stall, layer 51 stalls ~15.2 ms (halves PCIe stall vs direct GTT 31.6 ms!)
    const double stall_1slot = simulate(2, 1, 0, 0.85, 15.8);
    CHECK(stall_1slot < 16.0 && stall_1slot > 14.0, "2 host layers + 1-slot cuts PCIe stall in half vs direct GTT");

    // 8 host layers + 2-slot ping-pong: first 2 layers 100% hidden behind 44 HBM2 layers, passes 0..3 hazard-free
    const double stall_8l = simulate(8, 2, 0, 0.85, 15.8);
    CHECK(stall_8l < 8.0 * 15.8 - 30.0, "8 host layers hides >= 2 full layers of DMA behind HBM2 layers");

    // Extreme case: all 52 layers offloaded (first_host = 0, trigger_layer = 0) works hazard-free in 1-slot & 2-slot
    (void) simulate(52, 1, 0, 0.85, 15.8);
    (void) simulate(52, 2, 0, 0.85, 15.8);
}

// ------------------------------------------------------------------ 3. Paged KV env parsing & pool capacity planner
static void test_kv_paged_env_and_planner() {
    CHECK(!gl_parse_kv_paged(nullptr), "G9_GL_KV_PAGED unset -> false");
    CHECK(!gl_parse_kv_paged(""), "G9_GL_KV_PAGED empty -> false");
    CHECK(!gl_parse_kv_paged("0"), "G9_GL_KV_PAGED=0 -> false");
    CHECK(gl_parse_kv_paged("1"), "G9_GL_KV_PAGED=1 -> true");
    for (const char * bad : {"2", "-1", "true", "paged"}) {
        bool threw = false;
        try { (void) gl_parse_kv_paged(bad); } catch (const std::runtime_error &) { threw = true; }
        CHECK(threw, "invalid G9_GL_KV_PAGED throws runtime_error");
    }

    auto s_auto = gl_parse_kv_pages(nullptr);
    CHECK(s_auto.is_auto && !s_auto.was_set, "G9_GL_KV_PAGES unset -> auto");
    auto s_auto2 = gl_parse_kv_pages("auto");
    CHECK(s_auto2.is_auto && s_auto2.was_set, "G9_GL_KV_PAGES=auto");
    auto s_auto3 = gl_parse_kv_pages("0");
    CHECK(s_auto3.is_auto && s_auto3.was_set, "G9_GL_KV_PAGES=0 -> auto");
    auto s_exp = gl_parse_kv_pages("2048");
    CHECK(!s_exp.is_auto && s_exp.explicit_pages == 2048, "G9_GL_KV_PAGES=2048");
    for (const char * bad : {"-5", "abc", "100x", " 10"}) {
        bool threw = false;
        try { (void) gl_parse_kv_pages(bad); } catch (const std::runtime_error &) { threw = true; }
        CHECK(threw, "invalid G9_GL_KV_PAGES throws runtime_error");
    }

    // Muse Glimmer 1.5 30B (2x MI25, Hkv=1/card, 13 global layers, f16: 13 * 2 * 64 * 256 B = 425,984 B/page)
    constexpr size_t BPP_F16 = 13ull * 2 * 64 * 256;       // 416 KiB/page
    constexpr size_t BPP_ROT4 = 13ull * 2 * 64 * 72;       // 117 KiB/page
    constexpr size_t GiB = 1024ull * 1024ull * 1024ull;

    // 8 slots x 64K ctx (1024 pages/slot = 8192 linear pages = 3.25 GiB f16), with 1.5 GiB free:
    // auto caps pool cleanly into available VRAM (~3100 pages = 3x 64K shared across 8 slots!)
    const size_t planned_tight = gl_plan_kv_pages(s_auto, 65536, 8, BPP_F16, (size_t) (1.5 * (double) GiB));
    CHECK(planned_tight > 1024 && planned_tight < 8192, "8 slots x 64K tight VRAM auto-sizes pool to fit cleanly");
    CHECK(planned_tight * BPP_F16 <= (size_t) (1.5 * (double) GiB), "planned pool fits within free VRAM");

    // 8 slots x 64K ctx with rotor4 (117 KiB/page -> full 8192 pages = 0.91 GiB) with 4 GiB free: allocates full 8192 pages
    const size_t planned_rot4 = gl_plan_kv_pages(s_auto, 65536, 8, BPP_ROT4, 4 * GiB);
    CHECK(planned_rot4 == 8192, "ample VRAM allocates full n_slots * pages_per_slot");

    // Explicit G9_GL_KV_PAGES=1280 overrides auto (e.g., 1x 64K prefix + 256 unique pages across 8 slots!)
    CHECK(gl_plan_kv_pages(gl_parse_kv_pages("1280"), 65536, 8, BPP_F16, 4 * GiB) == 1280, "explicit G9_GL_KV_PAGES honored");
}

// ------------------------------------------------------------------ 4. Paged address translation & 64-token tile uniformity
static void test_paged_address_translation() {
    const int32_t ptbl[8] = {17, 3, 42, 0, 9, 100, 5, 31};
    for (int lp = 0; lp < 8; ++lp) {
        const int base = ptbl[lp] << GL_KV_PAGE_SHIFT;
        for (int off = 0; off < GL_KV_PAGE_SIZE; ++off) {
            const int pos = lp * GL_KV_PAGE_SIZE + off;
            const int phys = gl_paged_phys_row(ptbl, pos);
            CHECK(phys == ptbl[lp] * 64 + off, "phys_row == ptbl[pos >> 6] * 64 + (pos & 63)");
            CHECK(phys == (base | off), "64-token tile base | offset matches phys_row");
            CHECK((pos >> GL_KV_PAGE_SHIFT) == lp, "uniform page index across all 64 keys in tile");
        }
    }
    // Verify 32-key half-tiles (k_gl_attn) also stay strictly within a single physical page
    for (int pb = 0; pb < 8 * 64; pb += 32) {
        const int p0 = gl_paged_phys_row(ptbl, pb);
        const int p31 = gl_paged_phys_row(ptbl, pb + 31);
        CHECK(p31 - p0 == 31 && (p0 >> 6) == (p31 >> 6), "32-key half-tile stays contiguous in 1 physical page");
    }
}

// ------------------------------------------------------------------ 5. Full Paged CoW Global KV Simulator vs Linear Reference
// Simulates Glimmer's paged global KV pool + KvBlockArena + CoW page copy + prefix match/commit + O(1) fork +
// rollback + tree compaction + LRU eviction across up to 8 concurrent slots, asserting byte-for-byte identity
// against an independent linear per-slot reference KV buffer for every global KV format (f16, q8_0, rotor4).
struct PagedKvSim {
    int n_slots = 0;
    int n_ctx = 0;
    size_t row_bytes = 0;
    size_t page_bytes = 0;
    KvBlockArena arena;
    std::vector<uint8_t> phys_pool;             // [max_pages][64][row_bytes]
    std::vector<std::vector<uint8_t>> lin_ref;  // [n_slots][n_ctx][row_bytes]
    std::vector<int> n_past;                    // [n_slots]
    std::vector<std::vector<uint64_t>> hashes;  // [n_slots]
    std::vector<std::vector<int32_t>> tail;     // [n_slots]
    uint64_t lru_hits = 0;
    uint64_t cow_copies = 0;

    PagedKvSim(int slots, int ctx, size_t max_pages, size_t rbytes)
        : n_slots(slots), n_ctx(ctx), row_bytes(rbytes), page_bytes((size_t) GL_KV_PAGE_SIZE * rbytes),
          arena(max_pages, (size_t) slots, GL_KV_PAGE_SIZE, true),
          phys_pool(max_pages * page_bytes, 0),
          lin_ref((size_t) slots, std::vector<uint8_t>((size_t) ctx * rbytes, 0)),
          n_past((size_t) slots, 0),
          hashes((size_t) slots),
          tail((size_t) slots) {
        for (int s = 0; s < slots; ++s) {
            const int got = arena.acquire_slot();
            CHECK(got == s, "sim acquire_slot sequential id");
        }
        CHECK(arena.check_invariants(), "sim initial invariants");
    }

    // Deterministic synthetic KV row bytes for a token (unique to token id + position + format)
    void synth_row(int32_t tok, int pos, uint8_t * dst) const {
        uint64_t v = (uint64_t) (uint32_t) tok * 0x9e3779b97f4a7c15ull ^ ((uint64_t) pos * 0xbf58476d1ce4e5b9ull) ^ (uint64_t) row_bytes;
        for (size_t i = 0; i < row_bytes; ++i) {
            v ^= v >> 12; v ^= v << 25; v ^= v >> 27;
            dst[i] = (uint8_t) ((v * 2685821657736338717ull) >> 56);
        }
    }

    void copy_phys_page(int32_t old_p, int32_t new_p) {
        std::memcpy(&phys_pool[(size_t) new_p * page_bytes], &phys_pool[(size_t) old_p * page_bytes], page_bytes);
    }

    void prepare_write(int s, int p0, int nt) {
        if (arena.slot_tokens(s) > p0) rollback(s, p0);
        if ((p0 & GL_KV_PAGE_MASK) != 0) {
            const int lp = p0 >> GL_KV_PAGE_SHIFT;
            const KvCowResult cow = arena.ensure_writable(s, lp);
            if (!cow.ok) throw std::runtime_error("sim OOM on CoW");
            if (cow.copied) {
                copy_phys_page(cow.old_phys, cow.new_phys);
                ++cow_copies;
            }
        }
        if (!arena.grow_to(s, p0 + nt)) throw std::runtime_error("sim OOM on grow");
        CHECK(arena.check_invariants(), "invariants after prepare_write");
    }

    void write_tokens(int s, const int32_t * toks, int nt, bool commit_now = true) {
        const int p0 = n_past[(size_t) s];
        prepare_write(s, p0, nt);
        const auto & pt = arena.page_table(s);
        std::vector<uint8_t> row(row_bytes);
        for (int i = 0; i < nt; ++i) {
            const int pos = p0 + i;
            synth_row(toks[i], pos, row.data());
            const int phys = gl_paged_phys_row(pt.data(), pos);
            std::memcpy(&phys_pool[(size_t) phys * row_bytes], row.data(), row_bytes);
            std::memcpy(&lin_ref[(size_t) s][(size_t) pos * row_bytes], row.data(), row_bytes);
        }
        if (commit_now) n_past[(size_t) s] = p0 + nt;
    }

    void rollback(int s, int n_tokens) {
        if (arena.slot_tokens(s) > n_tokens) arena.rollback_to(s, n_tokens);
        const size_t keep_full = (size_t) (n_tokens >> GL_KV_PAGE_SHIFT);
        if (hashes[(size_t) s].size() > keep_full) {
            hashes[(size_t) s].resize(keep_full);
            tail[(size_t) s].clear();
        } else if (hashes[(size_t) s].size() == keep_full) {
            const size_t kt = (size_t) (n_tokens & GL_KV_PAGE_MASK);
            if (tail[(size_t) s].size() > kt) tail[(size_t) s].resize(kt);
        }
        n_past[(size_t) s] = n_tokens;
        CHECK(arena.check_invariants(), "invariants after rollback");
    }

    int match_prefix(int s, const int32_t * toks, int n) {
        const int n_full = std::min(n, n_ctx) >> GL_KV_PAGE_SHIFT;
        if (n_full <= 0) return 0;
        std::vector<uint64_t> hs((size_t) n_full);
        uint64_t ph = 0;
        for (int i = 0; i < n_full; ++i) {
            ph = KvBlockArena::hash_prefix_page(ph, toks + (size_t) i * GL_KV_PAGE_SIZE, GL_KV_PAGE_SIZE);
            hs[(size_t) i] = ph;
        }
        rollback(s, 0);
        uint64_t lru = 0;
        for (int i = 0; i < n_full; ++i) {
            const int32_t p = arena.lookup_hash(hs[(size_t) i]);
            if (p < 0) break;
            if (arena.page_refcnt(p) == 0) ++lru;
        }
        const size_t attached = arena.attach_prefix(s, hs.data(), (size_t) n_full);
        lru_hits += lru;
        hashes[(size_t) s].assign(hs.begin(), hs.begin() + (ptrdiff_t) attached);
        tail[(size_t) s].clear();
        const int matched = (int) attached * GL_KV_PAGE_SIZE;
        n_past[(size_t) s] = matched;
        // Populate linear reference for those matched prefix tokens
        for (int pos = 0; pos < matched; ++pos) synth_row(toks[pos], pos, &lin_ref[(size_t) s][(size_t) pos * row_bytes]);
        CHECK(arena.check_invariants(), "invariants after match_prefix");
        return matched;
    }

    void commit_tokens(int s, const int32_t * toks, int n_start, int n_count) {
        const int eff = std::min(n_count, std::max(0, n_past[(size_t) s] - n_start));
        const int max_p = std::min((int) arena.slot_pages(s), n_past[(size_t) s] >> GL_KV_PAGE_SHIFT);
        const int have = (int) hashes[(size_t) s].size() * GL_KV_PAGE_SIZE + (int) tail[(size_t) s].size();
        if (n_start > have || eff <= 0) return;
        const int skip = have - n_start;
        if (skip >= eff) return;
        uint64_t prev_h = hashes[(size_t) s].empty() ? 0ull : hashes[(size_t) s].back();
        for (int i = skip; i < eff; ++i) {
            tail[(size_t) s].push_back(toks[i]);
            if ((int) tail[(size_t) s].size() == GL_KV_PAGE_SIZE) {
                const int lp = (int) hashes[(size_t) s].size();
                if (lp >= max_p) { tail[(size_t) s].pop_back(); break; }
                const uint64_t h = KvBlockArena::hash_prefix_page(prev_h, tail[(size_t) s].data(), GL_KV_PAGE_SIZE);
                const KvCommitResult r = arena.commit_page(s, lp, h);
                CHECK(r.ok, "commit_page succeeded");
                hashes[(size_t) s].push_back(h);
                prev_h = h;
                tail[(size_t) s].clear();
            }
        }
        CHECK(arena.check_invariants(), "invariants after commit_tokens");
    }

    void fork_slot(int dst, int src) {
        if (arena.slot_tokens(src) > n_past[(size_t) src]) rollback(src, n_past[(size_t) src]);
        arena.release_slot(dst);
        const int got = arena.fork_slot(src);
        CHECK(got == dst, "fork_slot reused exact dst slot id");
        n_past[(size_t) dst] = n_past[(size_t) src];
        hashes[(size_t) dst] = hashes[(size_t) src];
        tail[(size_t) dst] = tail[(size_t) src];
        lin_ref[(size_t) dst] = lin_ref[(size_t) src];
        CHECK(arena.check_invariants(), "invariants after fork_slot");
    }

    // Verify slot s's paged KV matches its linear reference byte-for-byte across all [0 .. n_past[s])
    void assert_slot_exact(int s, const char * label) const {
        const auto & pt = arena.page_table(s);
        const int len = n_past[(size_t) s];
        bool ok = true;
        for (int pos = 0; pos < len; ++pos) {
            const int phys = gl_paged_phys_row(pt.data(), pos);
            if (std::memcmp(&phys_pool[(size_t) phys * row_bytes], &lin_ref[(size_t) s][(size_t) pos * row_bytes], row_bytes) != 0) {
                ok = false;
                break;
            }
        }
        CHECK(ok, label);
    }
};

static void test_paged_cow_multisession_formats() {
    // Test across all 3 global KV formats: f16 (256 B/head), q8_0 (136 B/head), rotor4 (72 B/head)
    for (size_t row_bytes : {(size_t) 256, (size_t) 136, (size_t) 72}) {
        // 8 concurrent slots, n_ctx = 1024 (16 pages/slot = 128 linear pages), tight physical pool = 40 pages!
        // Sharing a 512-token (8-page) system prompt across all 8 slots uses ONLY 8 physical pages instead of 64!
        PagedKvSim sim(8, 1024, 40, row_bytes);

        std::vector<int32_t> sys_prompt(512);
        for (int i = 0; i < 512; ++i) sys_prompt[(size_t) i] = 1000 + i;

        // Slot 0 prefills 512-token system prompt + 20 user tokens (532 total -> 9 pages, 8 full + 1 partial)
        std::vector<int32_t> req0 = sys_prompt;
        for (int i = 0; i < 20; ++i) req0.push_back(5000 + i);
        sim.write_tokens(0, req0.data(), (int) req0.size());
        sim.commit_tokens(0, req0.data(), 0, (int) req0.size());
        CHECK(sim.arena.used_pages() == 9, "slot 0 uses 9 pages (8 full + 1 partial)");
        sim.assert_slot_exact(0, "slot 0 matches linear byte-for-byte");

        // Slots 1..4 arrive with the SAME 512-token system prompt -> instant O(1) match_prefix skips all 512 tokens!
        for (int s = 1; s <= 4; ++s) {
            std::vector<int32_t> req = sys_prompt;
            for (int i = 0; i < 15; ++i) req.push_back(6000 + s * 100 + i);
            const int skipped = sim.match_prefix(s, req.data(), (int) req.size());
            CHECK(skipped == 512, "concurrent slot skips all 512 shared prefix tokens in O(1)");
            const uint64_t cows_before = sim.cow_copies;
            // Writing at exact 64-token boundary (512) allocates a new exclusive page -> ZERO CoW copies!
            sim.write_tokens(s, req.data() + skipped, (int) req.size() - skipped);
            sim.commit_tokens(s, req.data() + skipped, skipped, (int) req.size() - skipped);
            CHECK(sim.cow_copies == cows_before, "exact 64-token boundary write triggers 0 CoW copies");
            sim.assert_slot_exact(s, "shared-prefix slot matches linear byte-for-byte");
        }
        // 5 slots x 9 logical pages = 45 logical pages (> 40-page physical pool!), using only 8 + 5 = 13 physical pages!
        CHECK(sim.arena.total_logical_pages() == 45, "45 logical pages served > 40-page physical pool!");
        CHECK(sim.arena.used_pages() == 13, "only 13 physical pages used for 5 concurrent slots");
        CHECK(sim.arena.shared_pages_saved() == 32, "32 physical pages saved by CoW prefix sharing");

        // O(1) CoW fork of slot 0 (which has partial tail page 8 with 20 tokens!) into slots 5, 6, 7
        const uint64_t cows_pre_fork = sim.cow_copies;
        for (int dst = 5; dst <= 7; ++dst) {
            sim.fork_slot(dst, 0);
            sim.assert_slot_exact(dst, "forked slot matches source byte-for-byte before divergence");
        }
        CHECK(sim.arena.used_pages() == 13, "3x O(1) forks allocate 0 physical pages");
        CHECK(sim.cow_copies == cows_pre_fork, "fork itself triggers 0 CoW copies");
        CHECK(sim.arena.is_shared(0, 8) && sim.arena.page_refcnt(sim.arena.phys_page(0, 8)) == 4, "partial tail page 8 refcnt == 4");

        // Now slots 5, 6, 7 diverge mid-page at pos 532 (532 & 63 == 20 != 0) -> MUST trigger 1 CoW copy each!
        for (int dst = 5; dst <= 7; ++dst) {
            const uint64_t c0 = sim.cow_copies;
            const int32_t old_phys = sim.arena.phys_page(dst, 8);
            std::vector<int32_t> suffix(50);   // crosses page boundary 532 -> 582 (page 8 + page 9)
            for (int i = 0; i < 50; ++i) suffix[(size_t) i] = 9000 + dst * 100 + i;
            sim.write_tokens(dst, suffix.data(), (int) suffix.size());
            sim.commit_tokens(dst, suffix.data(), 532, (int) suffix.size());
            CHECK(sim.cow_copies == c0 + 1, "mid-page write on shared tail triggers exactly 1 CoW page copy");
            CHECK(sim.arena.phys_page(dst, 8) != old_phys, "CoW allocated fresh physical page for diverged tail");
            sim.assert_slot_exact(dst, "diverged forked slot matches linear byte-for-byte");
        }
        // Source slot 0 MUST remain completely untouched after all 3 forks diverged!
        sim.assert_slot_exact(0, "source slot 0 untouched after 3 forked children diverged mid-page");
        CHECK(sim.arena.page_refcnt(sim.arena.phys_page(0, 8)) == 1, "slot 0 tail page refcnt dropped back to 1");

        // Deduplication via commit_tokens: slot 1 writes exact same remaining 44 tokens of page 8 as slot 5 -> dedup frees 1 page!
        // First align slot 6 to match slot 7's exact tokens on page 8 by resetting slot 1 and writing slot 5's exact 64 tokens for page 8
        {
            std::vector<int32_t> dup_req = req0;   // 512 sys + 20 req0
            for (int i = 0; i < 44; ++i) dup_req.push_back(9000 + 5 * 100 + i);   // matches slot 5's full page 8 (512..575)!
            sim.match_prefix(1, dup_req.data(), 512);
            const size_t used_before_write = sim.arena.used_pages();
            sim.write_tokens(1, dup_req.data() + 512, 64);
            CHECK(sim.arena.used_pages() == used_before_write + 1, "new page allocated before commit dedup");
            sim.commit_tokens(1, dup_req.data() + 512, 512, 64);
            CHECK(sim.arena.used_pages() == used_before_write, "commit_tokens deduplicated identical page 8 and freed duplicate");
            CHECK(sim.arena.phys_page(1, 8) == sim.arena.phys_page(5, 8), "slot 1 and slot 5 now share exact physical page 8");
            sim.assert_slot_exact(1, "deduplicated slot 1 matches linear byte-for-byte");
        }

        // Speculative verify + partial commit + rollback across page boundary
        {
            const int p0 = sim.n_past[0]; // 532
            std::vector<int32_t> spec(60); // 532 -> 592 (crosses into page 9!)
            for (int i = 0; i < 60; ++i) spec[(size_t) i] = 7700 + i;
            sim.write_tokens(0, spec.data(), 60, /*commit_now=*/false);
            CHECK(sim.arena.slot_pages(0) == 10, "speculative verify allocated page 9");
            // Accept only 5 tokens (532 -> 537): page 9 must be freed back to pool!
            sim.rollback(0, p0 + 5);
            CHECK(sim.arena.slot_pages(0) == 9 && sim.n_past[0] == 537, "partial commit rolled back uncommitted page 9");
            sim.assert_slot_exact(0, "slot 0 after partial speculative commit matches linear byte-for-byte");
        }

        // Branching token-tree verify + gl_compact_plan_paged across 64-token page boundary!
        {
            // Advance slot 2 to pos0 = 572 (4 tokens before page boundary 576!) so tree crosses page 8 -> page 9!
            sim.match_prefix(2, sys_prompt.data(), 512);
            std::vector<int32_t> pad(60);
            for (int i = 0; i < 60; ++i) pad[(size_t) i] = 3300 + i;
            sim.write_tokens(2, pad.data(), 60);
            CHECK(sim.n_past[2] == 572, "slot 2 positioned 4 tokens before page boundary 576");

            // Tree with 10 nodes: positions 572..581 (nodes 0..3 in page 8, nodes 4..9 in page 9!)
            // Branching topology: 0 -> 1 -> 2 -> 3, 0 -> 4 -> 5 -> 6 -> 8 -> 9, 4 -> 7
            GlTreeSpec tr;
            tr.init_root(800);
            tr.add_node(801, 0); // 1
            tr.add_node(802, 1); // 2
            tr.add_node(803, 2); // 3
            tr.add_node(804, 0); // 4 (in page 9!)
            tr.add_node(805, 4); // 5 (in page 9!)
            tr.add_node(806, 5); // 6 (in page 9!)
            tr.add_node(807, 4); // 7 (in page 9!)
            tr.add_node(808, 6); // 8 (in page 9!)
            tr.add_node(809, 8); // 9 (in page 9!)
            CHECK(tr.valid(), "tree valid");
            const int acc[6] = {0, 4, 5, 6, 8, 9};
            CHECK(gl_tree_path_valid(tr, acc, 6), "accepted cross-page branch valid");

            const int pos0 = sim.n_past[2];
            sim.prepare_write(2, pos0, tr.n_nodes);
            const auto & pt = sim.arena.page_table(2);
            CHECK(pt.size() == 10, "tree crossed into page 9");
            CHECK(pt[8] != pt[9], "page 8 and page 9 are distinct physical pages");

            // Write tree node rows at temporary positions pos0 + u
            std::vector<std::vector<uint8_t>> tree_rows((size_t) tr.n_nodes, std::vector<uint8_t>(row_bytes));
            for (int u = 0; u < tr.n_nodes; ++u) {
                sim.synth_row(tr.tok[u], pos0 + u, tree_rows[(size_t) u].data());
                const int phys = gl_paged_phys_row(pt.data(), pos0 + u);
                std::memcpy(&sim.phys_pool[(size_t) phys * row_bytes], tree_rows[(size_t) u].data(), row_bytes);
            }
            // Execute gl_compact_plan_paged in-place (mirrors k_gl_compact_kv!)
            const GlCompactPlan pg = gl_compact_plan_paged(acc, 6, pos0, pt.data());
            CHECK(pg.n_moves == 5, "nodes 4,5,6,8,9 compact into positions pos0+1..pos0+5 (crossing page 9 -> page 8!)");
            for (int m = 0; m < pg.n_moves; ++m) {
                std::memcpy(&sim.phys_pool[(size_t) pg.dst[m] * row_bytes],
                            &sim.phys_pool[(size_t) pg.src[m] * row_bytes], row_bytes);
            }
            // Update linear reference with accepted branch rows at [pos0 .. pos0 + 5]
            for (int d = 0; d < 6; ++d) {
                std::memcpy(&sim.lin_ref[2][(size_t) (pos0 + d) * row_bytes], tree_rows[(size_t) acc[d]].data(), row_bytes);
            }
            sim.rollback(2, pos0 + 6);
            sim.assert_slot_exact(2, "cross-page commit_tree compacted rows match linear byte-for-byte");
        }

        // Clean LRU caching, instant re-attach, and LRU eviction under pool pressure
        {
            // Reset all 8 slots -> all hashed prefix pages move into clean LRU cache!
            for (int s = 0; s < 8; ++s) sim.rollback(s, 0);
            CHECK(sim.arena.used_pages() == 0, "0 active pages after resetting all 8 slots");
            CHECK(sim.arena.cached_pages() >= 8, "hashed prefix pages preserved in clean LRU cache");

            // Instant re-attach on slot 3 from clean LRU cache (0 prefill, lru_hits += 8!)
            const uint64_t lru_before = sim.lru_hits;
            const int matched = sim.match_prefix(3, sys_prompt.data(), 512);
            CHECK(matched == 512, "instant LRU re-attach recovered all 512 tokens");
            CHECK(sim.lru_hits == lru_before + 8, "lru_hits incremented by 8 promoted pages");
            sim.assert_slot_exact(3, "LRU re-attached slot 3 matches linear byte-for-byte");

            // Release slot 3 back to LRU, then flood pool with 40 fresh unhashed pages to force full LRU eviction
            sim.rollback(3, 0);
            CHECK(sim.arena.cached_pages() >= 8, "pages returned to LRU cache");
            std::vector<int32_t> flood(64 * 10); // 10 pages per slot x 4 slots = 40 pages (fills 100% of pool!)
            for (int s = 0; s < 4; ++s) {
                for (size_t i = 0; i < flood.size(); ++i) flood[i] = 50000 + s * 1000 + (int32_t) i;
                sim.write_tokens(s, flood.data(), (int) flood.size());
                sim.assert_slot_exact(s, "flood slot matches linear byte-for-byte after LRU eviction");
            }
            CHECK(sim.arena.used_pages() == 40 && sim.arena.cached_pages() == 0 && sim.arena.free_pages() == 0,
                  "LRU cache evicted cleanly to serve 100% pool capacity");
            // Sys prompt was evicted -> match_prefix returns 0 cleanly (no stale hits!)
            sim.rollback(0, 0);
            CHECK(sim.match_prefix(0, sys_prompt.data(), 512) == 0, "evicted prefix returns 0 cleanly");
        }
    }
}

int main() {
    test_host_prefetch_env_and_planner();
    test_host_prefetch_pipeline_simulation();
    test_kv_paged_env_and_planner();
    test_paged_address_translation();
    test_paged_cow_multisession_formats();
    printf("test_glimmer_paged_prefetch: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
