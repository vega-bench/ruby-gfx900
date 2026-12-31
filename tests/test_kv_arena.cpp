// Host unit tests for Wave 23 Track D:
// - KvBlockArena paged multi-slot CoW prefix sharing, fork, rollback, LRU cache, and 50K-op stress test (src/core/kv_arena.h)
// - VramCapCfg environment parsing and unified elastic VRAM target planning (src/core/exp_cache_plan.h)
//
// Build & run on macOS/Linux (no ROCm required):
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -Isrc/core tests/test_kv_arena.cpp -o /tmp/test_kv_arena && /tmp/test_kv_arena
#include "kv_arena.h"
#include "exp_cache_plan.h"
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace g9;

static int g_fail = 0;

static void check(bool ok, const std::string & what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
    g_fail += !ok;
}

static VramCapCfg vram_cfg_of(const std::map<std::string, std::string> & env) {
    return vram_cap_cfg_from([&](const char * name) -> const char * {
        const auto it = env.find(name);
        return it == env.end() ? nullptr : it->second.c_str();
    });
}

static void test_cow_8_slots_32k_prompt() {
    std::printf("kv_arena: 8 concurrent slots sharing 32K system prompt\n");
    constexpr int kPageSize = 64;
    constexpr int kPromptTokens = 32768;          // 32K shared system prompt + tool definitions
    constexpr int kPromptPages = kPromptTokens / kPageSize; // 512 pages
    constexpr int kUniqueTokens = 4096;           // 4K unique coding-agent turns per slot
    constexpr int kUniquePages = kUniqueTokens / kPageSize; // 64 pages
    constexpr int kSlots = 8;
    // Physical budget holds only 1,280 pages (80K physical tokens), yet serves 8 x 36K = 288K logical tokens!
    constexpr size_t kMaxPages = 1280;
    constexpr size_t kBytesPerPage = 131072;      // 128 KiB/page example

    KvBlockArena arena(kMaxPages, kSlots, kPageSize);
    check(arena.max_pages() == kMaxPages && arena.max_slots() == kSlots && arena.page_size() == kPageSize &&
          arena.page_shift() == 6 && arena.used_pages() == 0 && arena.free_pages() == kMaxPages,
          "initial arena state & accounting");

    // Generate deterministic chained content hashes for the 32K system prompt.
    std::vector<int32_t> prompt_tokens((size_t) kPromptTokens);
    for (int i = 0; i < kPromptTokens; ++i) prompt_tokens[(size_t) i] = 1000 + (i * 37) % 32000;
    std::vector<uint64_t> prompt_hashes((size_t) kPromptPages);
    uint64_t prev_h = 0;
    for (int p = 0; p < kPromptPages; ++p) {
        prev_h = KvBlockArena::hash_prefix_page(prev_h, prompt_tokens.data() + (size_t) p * kPageSize, kPageSize);
        prompt_hashes[(size_t) p] = prev_h;
    }

    // Slot 0 prefills and commits the 32K system prompt.
    int slots[kSlots];
    slots[0] = arena.acquire_slot();
    check(slots[0] == 0 && arena.grow_to(slots[0], kPromptTokens), "slot 0 acquires and grows to 32K");
    bool commit0_ok = true;
    for (int p = 0; p < kPromptPages; ++p) {
        const KvCommitResult r = arena.commit_page(slots[0], p, prompt_hashes[(size_t) p]);
        commit0_ok &= r.ok && !r.deduplicated && r.phys == arena.phys_page(slots[0], p);
    }
    check(commit0_ok && arena.used_pages() == kPromptPages && arena.shared_pages_saved() == 0 &&
          arena.effective_tokens_served() == (size_t) kPromptTokens,
          "slot 0 commits 512 unique prefix pages");

    // Slots 1..4 prefill chunk-by-chunk (1024 tokens = 16 pages/chunk) and deduplicate via commit_page.
    bool dedup_ok = true;
    for (int s = 1; s <= 4; ++s) {
        slots[s] = arena.acquire_slot();
        for (int p0 = 0; p0 < kPromptPages; p0 += 16) {
            const int end_tok = (p0 + 16) * kPageSize;
            dedup_ok &= arena.grow_to(slots[s], end_tok);
            for (int p = p0; p < p0 + 16; ++p) {
                const KvCommitResult r = arena.commit_page(slots[s], p, prompt_hashes[(size_t) p]);
                dedup_ok &= r.ok && r.deduplicated && r.phys == arena.phys_page(slots[0], p);
            }
        }
    }
    // Slots 5..6 attach the resident prefix directly via attach_prefix (zero temporary pages).
    bool attach_ok = true;
    for (int s = 5; s <= 6; ++s) {
        slots[s] = arena.acquire_slot();
        const size_t n = arena.attach_prefix(slots[s], prompt_hashes.data(), prompt_hashes.size());
        attach_ok &= (n == (size_t) kPromptPages) && (arena.page_table(slots[s]) == arena.page_table(slots[0]));
    }
    // Slot 7 forks slot 0 in O(1)-per-page CoW.
    slots[7] = arena.fork_slot(slots[0]);
    check(dedup_ok && attach_ok && slots[7] == 7 && arena.page_table(slots[7]) == arena.page_table(slots[0]),
          "slots 1..7 share identical physical page tables via commit_page, attach_prefix, and fork_slot");

    check(arena.used_pages() == kPromptPages &&
          arena.shared_pages_saved() == (size_t) (kSlots - 1) * kPromptPages &&
          arena.effective_tokens_served() == (size_t) kSlots * kPromptTokens,
          "8 slots sharing 32K prompt: used=512, shared_pages_saved=3584 (7x), effective_tokens=262144 (8x)");

    // Every slot now generates 4K unique tokens (64 unique pages each = 512 unique pages total across 8 slots).
    bool uniq_ok = true;
    for (int s = 0; s < kSlots; ++s) {
        std::vector<int32_t> new_phys;
        uniq_ok &= arena.grow_to(slots[s], kPromptTokens + kUniqueTokens, &new_phys);
        uniq_ok &= (new_phys.size() == (size_t) kUniquePages);
        uint64_t h = prompt_hashes.back();
        for (int u = 0; u < kUniquePages; ++u) {
            std::vector<int32_t> tok(kPageSize, 100000 + s * 1000 + u);
            h = KvBlockArena::hash_prefix_page(h, tok.data(), kPageSize);
            const KvCommitResult r = arena.commit_page(slots[s], kPromptPages + u, h);
            uniq_ok &= r.ok && !r.deduplicated;
        }
    }
    const size_t expected_used = (size_t) kPromptPages + (size_t) kSlots * kUniquePages; // 512 + 512 = 1024
    const size_t expected_tokens = (size_t) kSlots * (kPromptTokens + kUniqueTokens);    // 294,912
    const double cap_mult = (double) expected_tokens / (double) (expected_used * kPageSize);
    check(uniq_ok && arena.used_pages() == expected_used &&
          arena.free_pages() == kMaxPages - expected_used &&
          arena.shared_pages_saved() == (size_t) (kSlots - 1) * kPromptPages &&
          arena.bytes_used(kBytesPerPage) == expected_used * kBytesPerPage &&
          arena.effective_tokens_served() == expected_tokens &&
          cap_mult >= 4.0 && cap_mult <= 8.0 && arena.check_invariants(),
          "8 slots x (32K shared + 4K unique): 4.5x effective token capacity, exact accounting & invariants");

    // Release all slots and verify zero active pages (committed pages move to clean LRU cache, evictable to 0).
    for (int s = 0; s < kSlots; ++s) check(arena.release_slot(slots[s]), "release slot " + std::to_string(s));
    check(arena.used_pages() == 0 && arena.free_pages() == kMaxPages && arena.shared_pages_saved() == 0 &&
          arena.effective_tokens_served() == 0 && arena.cached_pages() == expected_used && arena.check_invariants(),
          "after releasing all 8 slots: used=0, free=max_pages, committed pages cached cleanly");
    const size_t evicted = arena.evict_lru_cached_pages(SIZE_MAX);
    check(evicted == expected_used && arena.cached_pages() == 0 && arena.unassigned_pages() == kMaxPages &&
          arena.resident_pages() == 0 && arena.check_invariants(),
          "evict_lru_cached_pages reclaims all clean cached pages cleanly");
}

static void test_lifecycle_cow_rollback_lru() {
    std::printf("kv_arena: fork, CoW ensure_writable, rollback, LRU eviction, edge cases\n");

    // Power-of-2 validation.
    bool bad_threw = true;
    for (int bad : {0, -64, 3, 48, 100}) {
        bool caught = false;
        try { KvBlockArena a(16, 4, bad); } catch (const std::invalid_argument &) { caught = true; }
        bad_threw &= caught;
    }
    check(bad_threw, "non-power-of-2 page_size rejected with invalid_argument");

    // Custom power-of-2 page size (16 tokens/page).
    KvBlockArena a(8, 3, 16);
    const int s0 = a.acquire_slot();
    check(s0 == 0 && a.grow_to(s0, 40), "grow slot 0 to 40 tokens (3 pages at page_size=16)");
    check(a.slot_pages(s0) == 3 && a.used_pages() == 3 && a.free_pages() == 5, "exact page rounding");

    // Commit pages 0 and 1.
    const uint64_t h0 = 0x1111ull, h1 = 0x2222ull;
    check(a.commit_page(s0, 0, h0).ok && a.commit_page(s0, 1, h1).ok, "commit pages 0..1");

    // Fork s0 -> s1, s2; s3 fails (max_slots=3).
    const int s1 = a.fork_slot(s0);
    const int s2 = a.fork_slot(s0);
    const int s3 = a.fork_slot(s0);
    check(s1 == 1 && s2 == 2 && s3 == -1 && a.active_slots() == 3 && a.used_pages() == 3 &&
          a.shared_pages_saved() == 6 && a.page_refcnt(a.phys_page(s0, 0)) == 3,
          "fork_slot shares all pages in O(1) and respects max_slots");

    // CoW split on s1 page 2 (partial tail page) before appending.
    const int32_t old_p2 = a.phys_page(s1, 2);
    const KvCowResult cow1 = a.ensure_writable(s1, 2);
    check(cow1.ok && cow1.copied && cow1.old_phys == old_p2 && cow1.new_phys != old_p2 &&
          a.phys_page(s1, 2) == cow1.new_phys && a.phys_page(s0, 2) == old_p2 &&
          a.page_refcnt(old_p2) == 2 && a.page_refcnt(cow1.new_phys) == 1 && a.used_pages() == 4,
          "ensure_writable CoW splits shared page and preserves sibling mappings");

    // Calling ensure_writable again on s1 page 2 is now exclusive -> no copy.
    const KvCowResult cow2 = a.ensure_writable(s1, 2);
    check(cow2.ok && !cow2.copied && cow2.old_phys == cow1.new_phys && cow2.new_phys == cow1.new_phys,
          "ensure_writable on exclusive page does not copy");

    // Rollback s2 from 40 tokens to 20 tokens (drops page 2, keeps pages 0..1).
    check(a.rollback_to(s2, 20) && a.slot_tokens(s2) == 20 && a.slot_pages(s2) == 2 &&
          a.page_refcnt(old_p2) == 1 && a.lookup_hash(h1) == a.phys_page(s0, 1),
          "rollback_to drops trailing page and keeps shared page 1 hash intact for s0/s1");

    // Rollback invalid arguments rejected.
    check(!a.rollback_to(s2, 21) && !a.rollback_to(s2, -1) && !a.rollback_to(99, 0),
          "rollback_to rejects invalid token counts and invalid slots");

    // Release s0 and s1; s2 is now sole owner of page 1 (which has hash h1 and is truncated at 20 tokens).
    check(a.release_slot(s0) && a.release_slot(s1), "release s0 and s1");
    check(a.page_refcnt(a.phys_page(s2, 1)) == 1 && a.lookup_hash(h1) == a.phys_page(s2, 1),
          "s2 is sole owner of page 1");
    // Exclusive ensure_writable on hashed page must unhash it!
    const KvCowResult cow_unhash = a.ensure_writable(s2, 1);
    check(cow_unhash.ok && !cow_unhash.copied && a.lookup_hash(h1) == -1,
          "ensure_writable on exclusive hashed page unhashes it before mutation");

    // Exhaust pool and test atomic grow_to failure + ensure_writable OOM failure.
    const int s_new = a.acquire_slot();
    check(s_new >= 0 && a.grow_to(s_new, 6 * 16), "fill remaining 6 pages (total used = 8/8)");
    check(a.used_pages() == 8 && a.free_pages() == 0, "pool completely full");
    const size_t pages_before = a.slot_pages(s_new);
    const int toks_before = a.slot_tokens(s_new);
    check(!a.grow_to(s_new, 7 * 16) && a.slot_pages(s_new) == pages_before && a.slot_tokens(s_new) == toks_before,
          "grow_to fails atomically when pool is exhausted");
    const int s_fork = a.fork_slot(s2);
    check(s_fork >= 0, "fork_slot still succeeds when pool is full (zero new pages)");
    const KvCowResult cow_oom = a.ensure_writable(s_fork, 0);
    check(!cow_oom.ok && !cow_oom.copied && cow_oom.new_phys == -1 && a.phys_page(s_fork, 0) == a.phys_page(s2, 0),
          "ensure_writable returns failure cleanly when pool is full");

    // Release everything; test strict LRU eviction order and auto-eviction on grow_to.
    check(a.release_slot(s2) && a.release_slot(s_new) && a.release_slot(s_fork), "release all slots");
    check(a.evict_lru_cached_pages(SIZE_MAX) <= 8 && a.cached_pages() == 0 && a.unassigned_pages() == 8,
          "arena completely clean");

    // Insert 4 cached pages in order A, B, C, D by committing & releasing sequentially.
    const uint64_t hashes[4] = {0xA0ull, 0xB0ull, 0xC0ull, 0xD0ull};
    for (int i = 0; i < 4; ++i) {
        const int s = a.acquire_slot();
        check(a.grow_to(s, 16) && a.commit_page(s, 0, hashes[i]).ok && a.release_slot(s),
              "cache page " + std::to_string(i));
    }
    check(a.cached_pages() == 4 && a.unassigned_pages() == 4 && a.used_pages() == 0 && a.free_pages() == 8,
          "4 clean cached pages + 4 unassigned free pages = 8 free_pages");
    // Touch B (cache hit -> becomes active then released -> moves to MRU tail! Order is now A, C, D, B).
    {
        const int s = a.acquire_slot();
        check(a.attach_prefix(s, &hashes[1], 1) == 1 && a.cached_pages() == 3 && a.used_pages() == 1,
              "attach_prefix hits clean LRU cached page B");
        check(a.release_slot(s) && a.cached_pages() == 4, "releasing B moves it to MRU tail");
    }
    // Evict 2 oldest -> must evict A and C, keeping D and B!
    check(a.evict_lru_cached_pages(2) == 2 &&
          a.lookup_hash(hashes[0]) == -1 && a.lookup_hash(hashes[2]) == -1 &&
          a.lookup_hash(hashes[3]) >= 0 && a.lookup_hash(hashes[1]) >= 0 &&
          a.cached_pages() == 2 && a.unassigned_pages() == 6,
          "evict_lru_cached_pages evicts in strict LRU order (A, C evicted; D, B kept)");

    // Grow a slot to 8 full pages: uses all 6 unassigned pages + auto-evicts the remaining 2 cached pages (D, B).
    {
        const int s = a.acquire_slot();
        check(a.grow_to(s, 8 * 16) && a.used_pages() == 8 && a.cached_pages() == 0 &&
              a.unassigned_pages() == 0 && a.lookup_hash(hashes[3]) == -1 && a.lookup_hash(hashes[1]) == -1,
              "grow_to automatically evicts clean LRU cached pages before reporting OOM");
        check(a.release_slot(s) && a.check_invariants(), "release & invariants");
    }

    // Verify cache_released = false disables clean caching.
    KvBlockArena nocache(8, 2, 16, /*cache_released=*/false);
    const int sn = nocache.acquire_slot();
    check(nocache.grow_to(sn, 16) && nocache.commit_page(sn, 0, 0x9999ull).ok && nocache.release_slot(sn) &&
          nocache.cached_pages() == 0 && nocache.unassigned_pages() == 8 && nocache.lookup_hash(0x9999ull) == -1 &&
          nocache.check_invariants(),
          "cache_released=false returns committed pages directly to raw free list");
}

static void test_randomized_stress_50k() {
    std::printf("kv_arena: 50,000 randomized stress operations with shadow KV data verification\n");
    constexpr size_t kMaxPages = 96;
    constexpr size_t kMaxSlots = 12;
    constexpr int kPageSize = 32;

    KvBlockArena arena(kMaxPages, kMaxSlots, kPageSize, /*cache_released=*/true);

    // Shadow physical KV memory: each physical page holds a 64-bit tag representing its KV content.
    std::vector<uint64_t> phys_data(kMaxPages, 0);
    // Expected per-slot logical page contents and token counts.
    struct ShadowSlot {
        bool active = false;
        int n_tokens = 0;
        std::vector<uint64_t> page_data;
    };
    std::vector<ShadowSlot> shadow(kMaxSlots);

    // Pool of shared prefix hashes (content tag == hash for committed pages so deduplication preserves data!).
    constexpr int kSharedHashes = 24;
    uint64_t shared_hashes[kSharedHashes];
    for (int i = 0; i < kSharedHashes; ++i) shared_hashes[i] = 0x5500000000000000ull + (uint64_t) (i + 1);

    std::mt19937_64 rng(20260401ull);
    uint64_t next_unique_tag = 1;

    bool data_ok = true;
    bool inv_ok = true;
    size_t n_acq = 0, n_rel = 0, n_fork = 0, n_grow = 0, n_commit = 0, n_cow = 0, n_rb = 0, n_attach = 0, n_evict = 0;

    auto active_list = [&]() {
        std::vector<int> v;
        for (int s = 0; s < (int) kMaxSlots; ++s) if (shadow[(size_t) s].active) v.push_back(s);
        return v;
    };

    for (int op = 0; op < 50000; ++op) {
        const auto act = active_list();
        const int choice = (int) (rng() % 100);

        if (act.empty() || choice < 10) {
            // Acquire slot
            const int s = arena.acquire_slot();
            if (s >= 0) {
                shadow[(size_t) s] = ShadowSlot{true, 0, {}};
                ++n_acq;
            }
        } else if (choice < 22) {
            // Release slot
            const int s = act[(size_t) (rng() % act.size())];
            data_ok &= arena.release_slot(s);
            shadow[(size_t) s] = ShadowSlot{};
            ++n_rel;
        } else if (choice < 34) {
            // Fork slot
            const int src = act[(size_t) (rng() % act.size())];
            const int dst = arena.fork_slot(src);
            if (dst >= 0) {
                shadow[(size_t) dst] = shadow[(size_t) src];
                ++n_fork;
            }
        } else if (choice < 54) {
            // Grow slot
            const int s = act[(size_t) (rng() % act.size())];
            ShadowSlot & sh = shadow[(size_t) s];
            const int delta = 1 + (int) (rng() % (kPageSize * 4));
            const int target = sh.n_tokens + delta;
            std::vector<int32_t> new_phys;
            const size_t old_pages = sh.page_data.size();
            if (arena.grow_to(s, target, &new_phys)) {
                sh.n_tokens = target;
                for (int32_t p : new_phys) {
                    const uint64_t tag = next_unique_tag++;
                    phys_data[(size_t) p] = tag;
                    sh.page_data.push_back(tag);
                }
                data_ok &= (sh.page_data.size() == old_pages + new_phys.size());
                data_ok &= (arena.slot_pages(s) == sh.page_data.size());
                ++n_grow;
            } else {
                // Atomic failure: verify untouched.
                data_ok &= (arena.slot_tokens(s) == sh.n_tokens && arena.slot_pages(s) == sh.page_data.size());
            }
        } else if (choice < 68) {
            // Commit a page (only exclusive pages so we can stamp content == hash cleanly in shadow model)
            const int s = act[(size_t) (rng() % act.size())];
            ShadowSlot & sh = shadow[(size_t) s];
            if (!sh.page_data.empty()) {
                const int lp = (int) (rng() % sh.page_data.size());
                const uint64_t h = (rng() % 3 == 0)
                    ? shared_hashes[(size_t) (rng() % kSharedHashes)]
                    : (0xAA00000000000000ull + (rng() % 64));
                const KvCowResult w = arena.ensure_writable(s, lp);
                if (w.ok) {
                    if (w.copied) phys_data[(size_t) w.new_phys] = phys_data[(size_t) w.old_phys];
                    // Write canonical content for hash `h` into this exclusive page before committing.
                    phys_data[(size_t) w.new_phys] = h;
                    sh.page_data[(size_t) lp] = h;
                    const KvCommitResult cr = arena.commit_page(s, lp, h);
                    data_ok &= cr.ok && (phys_data[(size_t) cr.phys] == h);
                    ++n_commit;
                }
            }
        } else if (choice < 80) {
            // CoW ensure_writable + mutate page (verify NO sibling slot's data changes!)
            const int s = act[(size_t) (rng() % act.size())];
            ShadowSlot & sh = shadow[(size_t) s];
            if (!sh.page_data.empty()) {
                const int lp = (int) (rng() % sh.page_data.size());
                const uint64_t expected_before = sh.page_data[(size_t) lp];
                const KvCowResult w = arena.ensure_writable(s, lp);
                if (w.ok) {
                    data_ok &= (phys_data[(size_t) w.old_phys] == expected_before);
                    if (w.copied) phys_data[(size_t) w.new_phys] = phys_data[(size_t) w.old_phys];
                    // Mutate exclusively owned page.
                    const uint64_t mutated = next_unique_tag++;
                    phys_data[(size_t) w.new_phys] = mutated;
                    sh.page_data[(size_t) lp] = mutated;
                    ++n_cow;
                }
            }
        } else if (choice < 90) {
            // Rollback
            const int s = act[(size_t) (rng() % act.size())];
            ShadowSlot & sh = shadow[(size_t) s];
            const int target = sh.n_tokens > 0 ? (int) (rng() % (uint64_t) (sh.n_tokens + 1)) : 0;
            data_ok &= arena.rollback_to(s, target);
            sh.n_tokens = target;
            sh.page_data.resize((size_t) arena.pages_for_tokens(target));
            ++n_rb;
        } else if (choice < 95) {
            // Attach prefix on an empty or page-aligned slot
            const int s = act[(size_t) (rng() % act.size())];
            ShadowSlot & sh = shadow[(size_t) s];
            if ((sh.n_tokens % kPageSize) == 0) {
                uint64_t seq[4];
                const size_t len = 1 + (size_t) (rng() % 4);
                for (size_t i = 0; i < len; ++i) seq[i] = shared_hashes[(size_t) (rng() % kSharedHashes)];
                const size_t n = arena.attach_prefix(s, seq, len);
                for (size_t i = 0; i < n; ++i) {
                    sh.page_data.push_back(seq[i]);
                    sh.n_tokens += kPageSize;
                }
                if (n > 0) ++n_attach;
            }
        } else {
            // Explicit LRU eviction
            const size_t want = 1 + (size_t) (rng() % 8);
            const size_t before = arena.cached_pages();
            const size_t got = arena.evict_lru_cached_pages(want);
            data_ok &= (got == std::min(want, before));
            if (got > 0) ++n_evict;
        }

        // Verify full shadow data consistency & structural invariants periodically.
        if ((op & 255) == 255) {
            inv_ok &= arena.check_invariants();
            for (int s = 0; s < (int) kMaxSlots; ++s) {
                const ShadowSlot & sh = shadow[(size_t) s];
                data_ok &= (arena.slot_active(s) == sh.active);
                if (!sh.active) continue;
                data_ok &= (arena.slot_tokens(s) == sh.n_tokens);
                const auto & pt = arena.page_table(s);
                data_ok &= (pt.size() == sh.page_data.size());
                for (size_t lp = 0; lp < pt.size() && lp < sh.page_data.size(); ++lp) {
                    data_ok &= (phys_data[(size_t) pt[lp]] == sh.page_data[lp]);
                }
            }
        }
    }

    check(inv_ok, "50,000 random ops: all structural invariants hold");
    check(data_ok, "50,000 random ops: zero cross-slot corruption in shadow KV memory");
    check(n_acq > 500 && n_rel > 500 && n_fork > 500 && n_grow > 1000 && n_commit > 1000 &&
          n_cow > 1000 && n_rb > 1000 && n_attach > 50 && n_evict > 50,
          "all operation families heavily exercised (acq=" + std::to_string(n_acq) +
          " fork=" + std::to_string(n_fork) + " cow=" + std::to_string(n_cow) +
          " rb=" + std::to_string(n_rb) + " attach=" + std::to_string(n_attach) +
          " evict=" + std::to_string(n_evict) + ")");

    // Drain every remaining slot and verify ZERO page leaks!
    for (int s = 0; s < (int) kMaxSlots; ++s) {
        if (shadow[(size_t) s].active) check(arena.release_slot(s), "drain slot " + std::to_string(s));
    }
    const size_t rem_cached = arena.cached_pages();
    const size_t drained = arena.evict_lru_cached_pages(SIZE_MAX);
    check(drained == rem_cached && arena.active_slots() == 0 && arena.used_pages() == 0 &&
          arena.cached_pages() == 0 && arena.unassigned_pages() == kMaxPages &&
          arena.free_pages() == kMaxPages && arena.shared_pages_saved() == 0 &&
          arena.effective_tokens_served() == 0 && arena.check_invariants(),
          "zero page leaks after draining all slots and evicting LRU cache");
}

static void test_vram_cap_planner() {
    std::printf("exp_cache_plan: VramCapCfg env parsing & elastic target planner\n");

    // 1. Defaults
    const VramCapCfg def = vram_cfg_of({});
    check(!def.gemm_transient && !def.gemm_1slot && !def.gl_vision_lazy && !def.gl_swa_q8 &&
          def.gl_host_layers == 0 && !def.nemo_kv_host && !def.nemo_ik_q8 && !def.nemo_ik_host &&
          !def.nemo_pf_slim && !def.qsa_ip_q8,
          "VramCapCfg defaults: all switches off, gl_host_layers=0");
    check(vram_cap_gemm_slot_factor(def) == 2 && vram_cap_gemm_persistent_factor(def) == 1,
          "default Gemm factors: slot_factor=2, persistent_factor=1");

    // 2. All overrides enabled
    const VramCapCfg all = vram_cfg_of({
        {"G9_GEMM_TRANSIENT", "1"},
        {"G9_GEMM_1SLOT", "1"},
        {"G9_GL_VISION_LAZY", "1"},
        {"G9_GL_SWA_KV", "q8_0"},
        {"G9_GL_HOST_LAYERS", "12"},
        {"G9_NEMO_KV_HOST", "1"},
        {"G9_NEMO_IK_Q8", "1"},
        {"G9_NEMO_IK_HOST", "1"},
        {"G9_NEMO_PF_SLIM", "1"},
        {"G9_QSA_IP_Q8", "1"},
    });
    check(all.gemm_transient && all.gemm_1slot && all.gl_vision_lazy && all.gl_swa_q8 &&
          all.gl_host_layers == 12 && all.nemo_kv_host && all.nemo_ik_q8 && all.nemo_ik_host &&
          all.nemo_pf_slim && all.qsa_ip_q8,
          "VramCapCfg overrides: every env var parsed");
    check(vram_cap_gemm_slot_factor(all) == 1 && vram_cap_gemm_persistent_factor(all) == 0,
          "override Gemm factors: slot_factor=1, persistent_factor=0");

    // 3. G9_GL_HOST_LAYERS auto, -1, invalid, clamped
    check(vram_cfg_of({{"G9_GL_HOST_LAYERS", "auto"}}).gl_host_layers == -1 &&
          vram_cfg_of({{"G9_GL_HOST_LAYERS", "AUTO"}}).gl_host_layers == -1 &&
          vram_cfg_of({{"G9_GL_HOST_LAYERS", "-1"}}).gl_host_layers == -1,
          "G9_GL_HOST_LAYERS=auto/AUTO/-1 -> -1");
    check(vram_cfg_of({{"G9_GL_HOST_LAYERS", "0"}}).gl_host_layers == 0 &&
          vram_cfg_of({{"G9_GL_HOST_LAYERS", ""}}).gl_host_layers == 0 &&
          vram_cfg_of({{"G9_GL_HOST_LAYERS", "bogus"}}).gl_host_layers == 0 &&
          vram_cfg_of({{"G9_GL_HOST_LAYERS", "12abc"}}).gl_host_layers == 0 &&
          vram_cfg_of({{"G9_GL_HOST_LAYERS", "-5"}}).gl_host_layers == 0,
          "G9_GL_HOST_LAYERS invalid/negative values default safely to 0");
    check(vram_cfg_of({{"G9_GL_HOST_LAYERS", "99999"}}).gl_host_layers == VRAM_CAP_MAX_HOST_LAYERS,
          "G9_GL_HOST_LAYERS upper-clamped to VRAM_CAP_MAX_HOST_LAYERS");

    // 4. G9_GL_SWA_KV case-insensitivity and rejection of other KV types
    check(vram_cfg_of({{"G9_GL_SWA_KV", "Q8_0"}}).gl_swa_q8 &&
          !vram_cfg_of({{"G9_GL_SWA_KV", "f16"}}).gl_swa_q8 &&
          !vram_cfg_of({{"G9_GL_SWA_KV", "rotor4"}}).gl_swa_q8 &&
          !vram_cfg_of({{"G9_GL_SWA_KV", "1"}}).gl_swa_q8 &&
          !vram_cfg_of({{"G9_GL_SWA_KV", ""}}).gl_swa_q8,
          "G9_GL_SWA_KV only enables gl_swa_q8 for q8_0 / Q8_0");

    // 5. Boolean parser edge cases
    check(vram_cfg_of({{"G9_GEMM_TRANSIENT", "true"}}).gemm_transient &&
          vram_cfg_of({{"G9_GEMM_TRANSIENT", "ON"}}).gemm_transient &&
          vram_cfg_of({{"G9_GEMM_TRANSIENT", "yes"}}).gemm_transient &&
          !vram_cfg_of({{"G9_GEMM_TRANSIENT", "0"}}).gemm_transient &&
          !vram_cfg_of({{"G9_GEMM_TRANSIENT", "false"}}).gemm_transient &&
          !vram_cfg_of({{"G9_GEMM_TRANSIENT", "off"}}).gemm_transient &&
          !vram_cfg_of({{"G9_GEMM_TRANSIENT", "garbage"}}).gemm_transient,
          "boolean env parser handles numeric, symbolic, and invalid values cleanly");

    // 6. Elastic target calculation
    constexpr size_t MiB = 1ull << 20;
    constexpr size_t GiB = 1ull << 30;
    {
        const VramElasticTarget t = vram_cap_elastic_target(1 * GiB, 1536 * MiB, 512 * MiB);
        check(t.needs_shrink() && !t.can_reclaim() && t.shrink_bytes == 1 * GiB && t.reclaim_bytes == 0,
              "elastic target shrink: free=1GiB, need=1.5GiB, min_free=0.5GiB -> shrink 1GiB");
    }
    {
        const VramElasticTarget t = vram_cap_elastic_target(4 * GiB, 512 * MiB, 512 * MiB);
        check(!t.needs_shrink() && t.can_reclaim() && t.shrink_bytes == 0 && t.reclaim_bytes == 3 * GiB,
              "elastic target reclaim: free=4GiB, need=0.5GiB, min_free=0.5GiB -> reclaim 3GiB");
    }
    {
        const VramElasticTarget t = vram_cap_elastic_target(1 * GiB, 512 * MiB, 512 * MiB);
        check(!t.needs_shrink() && !t.can_reclaim() && t.shrink_bytes == 0 && t.reclaim_bytes == 0,
              "elastic target balanced: free==need+min_free -> 0 shrink, 0 reclaim");
    }
    {
        const VramElasticTarget t = vram_cap_elastic_target(2 * GiB, SIZE_MAX - 100, 500);
        check(t.needs_shrink() && t.shrink_bytes == SIZE_MAX - 2 * GiB && t.reclaim_bytes == 0,
              "elastic target saturates safely without size_t overflow");
    }

    // 7. End-to-end coordination between KvBlockArena, VramElasticTarget, and ExpCache exp_plan_shrink/grow
    {
        constexpr size_t slot_bytes = 1 * MiB;
        const int per = exp_chunk_slots(slot_bytes);
        std::vector<ExpSlots> es(4);
        std::vector<std::vector<float>> scores(4, std::vector<float>(64, 1.0f));
        std::vector<ExpPlanLayer> layers;
        for (int i = 0; i < 4; ++i) {
            es[i].place(exp_hot_order(scores[i]), 64, per, 64);
            layers.push_back(ExpPlanLayer{&es[i], &scores[i], slot_bytes, per});
        }
        // Suppose KV arena needs 64 MiB for new slots, card has 32 MiB free, min_free is 32 MiB -> need 64 MiB shrink.
        const VramElasticTarget shrink_t = vram_cap_elastic_target(32 * MiB, 64 * MiB, 32 * MiB);
        size_t freed = 0;
        const std::vector<int> take = exp_plan_shrink(layers, shrink_t.shrink_bytes, &freed);
        for (int i = 0; i < 4; ++i) (void) es[i].pop_chunks(take[(size_t) i], scores[(size_t) i]);
        check(shrink_t.shrink_bytes == 64 * MiB && freed >= 64 * MiB,
              "elastic target drives exp_plan_shrink to free >= 64 MiB for KV arena growth");

        // After KV slots finish and Gemm releases transient scratch, card has 160 MiB free -> reclaim!
        const VramElasticTarget grow_t = vram_cap_elastic_target(160 * MiB, 0, 32 * MiB);
        const std::vector<ExpGrow> plan = exp_plan_grow(layers, grow_t.reclaim_bytes);
        size_t reclaimed = 0;
        for (const ExpGrow & g : plan) reclaimed += exp_chunk_bytes(g.slots, slot_bytes);
        check(grow_t.reclaim_bytes == 128 * MiB && reclaimed >= 64 * MiB && reclaimed <= grow_t.reclaim_bytes,
              "elastic target drives exp_plan_grow to reclaim freed VRAM back into ExpCache");
    }
}

int main() {
    test_cow_8_slots_32k_prompt();
    test_lifecycle_cow_rollback_lru();
    test_randomized_stress_50k();
    test_vram_cap_planner();
    std::printf("\n%s (%d failure%s)\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail, g_fail == 1 ? "" : "s");
    return g_fail == 0 ? 0 : 1;
}
