// Reusable paged multi-slot KV block arena with Copy-on-Write (CoW) prefix sharing.
// Pure header-only C++17 (no HIP, no ggml) so host unit tests and GPU engines include it cleanly.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace g9 {

struct KvCommitResult {
    int32_t phys = -1;          // physical page ID now backing (slot, logical_page), or -1 on error
    bool deduplicated = false;  // true if an existing identical page was reused and the duplicate was freed
    bool ok = false;
};

struct KvCowResult {
    int32_t old_phys = -1;      // physical page ID prior to ensure_writable
    int32_t new_phys = -1;      // writable physical page ID (== old_phys when no copy needed, -1 on OOM/error)
    bool copied = false;        // true iff caller must copy 1 page of KV data from old_phys -> new_phys
    bool ok = false;
};

// Fixed-page-size physical KV page allocator over a shared global budget `max_pages` across up to `max_slots`
// concurrent sequences, with hash-indexed CoW prefix deduplication, O(1)-per-page slot fork, speculative rollback,
// and optional clean LRU prefix caching on released pages.
//
// Conservation invariants (always true):
//   used_pages() + free_pages() == max_pages()
//   used_pages() + cached_pages() + unassigned_pages() == max_pages()
//   shared_pages_saved() == total_logical_pages() - used_pages()
class KvBlockArena {
public:
    explicit KvBlockArena(size_t max_pages = 0, size_t max_slots = 0, int page_size = 64, bool cache_released = true) {
        reset(max_pages, max_slots, page_size, cache_released);
    }

    void reset(size_t max_pages, size_t max_slots, int page_size = 64, bool cache_released = true) {
        if (page_size <= 0 || (page_size & (page_size - 1)) != 0) {
            throw std::invalid_argument("KvBlockArena: page_size must be a positive power of 2");
        }
        max_pages_ = max_pages;
        max_slots_ = max_slots;
        page_size_ = page_size;
        page_shift_ = 0;
        for (int v = page_size_; v > 1; v >>= 1) ++page_shift_;
        cache_released_ = cache_released;

        pages_.assign(max_pages_, PageMeta{});
        free_list_.clear();
        free_list_.reserve(max_pages_);
        for (size_t i = max_pages_; i > 0; --i) free_list_.push_back((int32_t) (i - 1));

        slots_.assign(max_slots_, SlotState{});
        free_slots_.clear();
        free_slots_.reserve(max_slots_);
        for (size_t i = max_slots_; i > 0; --i) free_slots_.push_back((int) (i - 1));

        hash_to_phys_.clear();
        if (max_pages_ > 0) hash_to_phys_.reserve(max_pages_ * 2);

        lru_head_ = -1;
        lru_tail_ = -1;
        active_pages_ = 0;
        cached_pages_ = 0;
        total_logical_pages_ = 0;
        active_slots_ = 0;
    }

    // ---- configuration ----

    size_t max_pages() const { return max_pages_; }
    size_t max_slots() const { return max_slots_; }
    int page_size() const { return page_size_; }
    int page_shift() const { return page_shift_; }
    bool cache_released() const { return cache_released_; }

    int pages_for_tokens(int n_tokens) const {
        if (n_tokens <= 0) return 0;
        return (n_tokens + page_size_ - 1) >> page_shift_;
    }

    // Chained 64-bit content hash for a full prefix page: H_i = hash(H_{i-1}, tokens[0..count)).
    static uint64_t hash_prefix_page(uint64_t prev_hash, const int32_t * tokens, size_t count) {
        auto mix = [](uint64_t x) -> uint64_t {
            x += 0x9e3779b97f4a7c15ull;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
            return x ^ (x >> 31);
        };
        uint64_t h = mix(prev_hash ^ 0x243f6a8885a308d3ull ^ (uint64_t) count);
        for (size_t i = 0; i < count; ++i) {
            h = mix(h ^ (uint64_t) (uint32_t) tokens[i]);
        }
        return h;
    }

    // ---- sequence lifecycle ----

    int acquire_slot() {
        if (free_slots_.empty()) return -1;
        const int s = free_slots_.back();
        free_slots_.pop_back();
        SlotState & st = slots_[(size_t) s];
        st.active = true;
        st.n_tokens = 0;
        st.pages.clear();
        ++active_slots_;
        return s;
    }

    bool release_slot(int slot) {
        if (!valid_slot_(slot)) return false;
        SlotState & st = slots_[(size_t) slot];
        for (int32_t p : st.pages) release_mapping_(p);
        st.pages.clear();
        st.n_tokens = 0;
        st.active = false;
        --active_slots_;
        free_slots_.push_back(slot);
        return true;
    }

    // Instant CoW fork of an active slot: shares all physical pages with zero allocations.
    // Returns the new slot ID, or -1 if src_slot is invalid or no slot is available.
    int fork_slot(int src_slot) {
        if (!valid_slot_(src_slot)) return -1;
        const int dst_slot = acquire_slot();
        if (dst_slot < 0) return -1;
        const SlotState & src = slots_[(size_t) src_slot];
        SlotState & dst = slots_[(size_t) dst_slot];
        dst.n_tokens = src.n_tokens;
        dst.pages = src.pages;
        for (int32_t p : dst.pages) {
            ++pages_[(size_t) p].refcnt;
            ++total_logical_pages_;
        }
        return dst_slot;
    }

    // Grows `slot` to hold `n_tokens`. Allocates physical pages as needed (evicting clean LRU cached pages
    // automatically if the raw free list is empty). Atomic: on failure (pool exhausted), leaves `slot` unchanged.
    // If `new_phys_out` is non-null, writes the newly allocated physical page IDs into it.
    bool grow_to(int slot, int n_tokens, std::vector<int32_t> * new_phys_out = nullptr) {
        if (!valid_slot_(slot) || n_tokens < 0) return false;
        SlotState & st = slots_[(size_t) slot];
        if (n_tokens <= st.n_tokens) {
            if (new_phys_out) new_phys_out->clear();
            return true;
        }
        const size_t need = (size_t) pages_for_tokens(n_tokens);
        const size_t have = st.pages.size();
        const size_t add = need > have ? (need - have) : 0;
        if (add > free_pages()) return false;

        if (new_phys_out) {
            new_phys_out->clear();
            new_phys_out->reserve(add);
        }
        st.pages.reserve(need);
        for (size_t i = 0; i < add; ++i) {
            const int32_t p = alloc_page_();
            PageMeta & pm = pages_[(size_t) p];
            pm.refcnt = 1;
            pm.has_hash = false;
            pm.hash = 0;
            pm.cached = false;
            ++active_pages_;
            ++total_logical_pages_;
            st.pages.push_back(p);
            if (new_phys_out) new_phys_out->push_back(p);
        }
        st.n_tokens = n_tokens;
        return true;
    }

    // Rolls `slot` back to `n_tokens` (speculative verify rollback / tree compaction).
    // Releases pages past the new token boundary and unhashes a truncated exclusive tail page.
    bool rollback_to(int slot, int n_tokens) {
        if (!valid_slot_(slot) || n_tokens < 0) return false;
        SlotState & st = slots_[(size_t) slot];
        if (n_tokens > st.n_tokens) return false;
        const size_t keep = (size_t) pages_for_tokens(n_tokens);
        while (st.pages.size() > keep) {
            release_mapping_(st.pages.back());
            st.pages.pop_back();
        }
        if (keep > 0 && (n_tokens & (page_size_ - 1)) != 0) {
            const int32_t tail = st.pages.back();
            PageMeta & pm = pages_[(size_t) tail];
            // Exclusive truncated page is no longer a complete content-addressed prefix page.
            if (pm.refcnt == 1 && pm.has_hash) unhash_page_(tail);
        }
        st.n_tokens = n_tokens;
        return true;
    }

    // ---- CoW prefix sharing & cache ----

    // Commits a prefix page under `content_hash`. If another active or clean-cached page already holds
    // `content_hash`, redirects `(slot, logical_page)` to it and releases the duplicate page.
    KvCommitResult commit_page(int slot, int logical_page, uint64_t content_hash) {
        if (!valid_slot_(slot) || logical_page < 0) return KvCommitResult{};
        SlotState & st = slots_[(size_t) slot];
        if ((size_t) logical_page >= st.pages.size()) return KvCommitResult{};

        const int32_t cur = st.pages[(size_t) logical_page];
        PageMeta & cur_pm = pages_[(size_t) cur];

        if (cur_pm.has_hash) {
            if (cur_pm.hash == content_hash) {
                return KvCommitResult{cur, false, true};
            }
            if (cur_pm.refcnt > 1) {
                // Cannot re-tag a shared page in place; allow switching only if `content_hash` already exists.
                const auto it = hash_to_phys_.find(content_hash);
                if (it == hash_to_phys_.end()) return KvCommitResult{};
                const int32_t target = it->second;
                ref_inc_(target);
                release_mapping_(cur);
                ++total_logical_pages_;
                st.pages[(size_t) logical_page] = target;
                return KvCommitResult{target, true, true};
            }
            unhash_page_(cur);
        }

        const auto it = hash_to_phys_.find(content_hash);
        if (it != hash_to_phys_.end()) {
            const int32_t existing = it->second;
            if (existing == cur) {
                cur_pm.has_hash = true;
                cur_pm.hash = content_hash;
                return KvCommitResult{cur, false, true};
            }
            // Promote existing (active or clean-cached) page first so alloc/eviction state stays consistent.
            ref_inc_(existing);
            release_mapping_(cur);
            ++total_logical_pages_;
            st.pages[(size_t) logical_page] = existing;
            return KvCommitResult{existing, true, true};
        }

        cur_pm.has_hash = true;
        cur_pm.hash = content_hash;
        hash_to_phys_.emplace(content_hash, cur);
        return KvCommitResult{cur, false, true};
    }

    // Ensures `(slot, logical_page)` is exclusively owned (`refcnt == 1`) and unhashed for mutation.
    // If currently shared (`refcnt > 1`), allocates a fresh physical page and returns `{old_phys, new_phys, true, true}`
    // so the caller copies just that 1 page before mutating `new_phys`.
    KvCowResult ensure_writable(int slot, int logical_page) {
        if (!valid_slot_(slot) || logical_page < 0) return KvCowResult{};
        SlotState & st = slots_[(size_t) slot];
        if ((size_t) logical_page >= st.pages.size()) return KvCowResult{};

        const int32_t old_p = st.pages[(size_t) logical_page];
        PageMeta & old_pm = pages_[(size_t) old_p];
        if (old_pm.refcnt == 1) {
            if (old_pm.has_hash) unhash_page_(old_p);
            return KvCowResult{old_p, old_p, false, true};
        }

        const int32_t new_p = alloc_page_();
        if (new_p < 0) return KvCowResult{old_p, -1, false, false};

        --old_pm.refcnt; // was >= 2, stays >= 1 (active)
        PageMeta & new_pm = pages_[(size_t) new_p];
        new_pm.refcnt = 1;
        new_pm.has_hash = false;
        new_pm.hash = 0;
        new_pm.cached = false;
        ++active_pages_;
        st.pages[(size_t) logical_page] = new_p;
        return KvCowResult{old_p, new_p, true, true};
    }

    // Attaches leading already-resident (active or clean-cached) full prefix pages directly to `slot`
    // (must currently be on a page boundary, e.g., empty slot). Returns number of leading pages attached.
    size_t attach_prefix(int slot, const uint64_t * page_hashes, size_t n_pages) {
        if (!valid_slot_(slot) || !page_hashes || n_pages == 0) return 0;
        SlotState & st = slots_[(size_t) slot];
        if ((st.n_tokens & (page_size_ - 1)) != 0) return 0;
        size_t attached = 0;
        for (size_t i = 0; i < n_pages; ++i) {
            const auto it = hash_to_phys_.find(page_hashes[i]);
            if (it == hash_to_phys_.end()) break;
            const int32_t p = it->second;
            ref_inc_(p);
            st.pages.push_back(p);
            st.n_tokens += page_size_;
            ++total_logical_pages_;
            ++attached;
        }
        return attached;
    }

    // Returns physical page ID if `content_hash` is currently resident (active or clean-cached), else -1.
    int32_t lookup_hash(uint64_t content_hash) const {
        const auto it = hash_to_phys_.find(content_hash);
        return it == hash_to_phys_.end() ? -1 : it->second;
    }

    // Evicts up to `n` clean (refcnt == 0) cached prefix pages in LRU order back to the raw free list.
    // Returns the number of pages evicted.
    size_t evict_lru_cached_pages(size_t n) {
        size_t evicted = 0;
        while (evicted < n && lru_head_ >= 0) {
            const int32_t p = lru_pop_front_();
            PageMeta & pm = pages_[(size_t) p];
            if (pm.has_hash) unhash_page_(p);
            pm.cached = false;
            --cached_pages_;
            free_list_.push_back(p);
            ++evicted;
        }
        return evicted;
    }

    // ---- per-slot queries ----

    bool slot_active(int slot) const { return valid_slot_(slot); }
    int slot_tokens(int slot) const { return valid_slot_(slot) ? slots_[(size_t) slot].n_tokens : 0; }
    size_t slot_pages(int slot) const { return valid_slot_(slot) ? slots_[(size_t) slot].pages.size() : 0; }
    size_t active_slots() const { return active_slots_; }

    const std::vector<int32_t> & page_table(int slot) const {
        static const std::vector<int32_t> kEmpty;
        return valid_slot_(slot) ? slots_[(size_t) slot].pages : kEmpty;
    }

    int32_t phys_page(int slot, int logical_page) const {
        if (!valid_slot_(slot) || logical_page < 0) return -1;
        const auto & pt = slots_[(size_t) slot].pages;
        return (size_t) logical_page < pt.size() ? pt[(size_t) logical_page] : -1;
    }

    int32_t page_refcnt(int32_t phys) const {
        if (phys < 0 || (size_t) phys >= max_pages_) return 0;
        return pages_[(size_t) phys].refcnt;
    }

    bool is_shared(int slot, int logical_page) const {
        const int32_t p = phys_page(slot, logical_page);
        return p >= 0 && pages_[(size_t) p].refcnt > 1;
    }

    // ---- accounting & elastic coordination ----

    // Active physical pages currently mapped by at least one live slot (refcnt > 0).
    size_t used_pages() const { return active_pages_; }
    // Total physical pages available for allocation (raw free list + clean evictable LRU cached pages).
    size_t free_pages() const { return free_list_.size() + cached_pages_; }
    // Clean unreferenced prefix pages retained in the LRU cache for future prefix hits.
    size_t cached_pages() const { return cached_pages_; }
    // Completely unassigned pages on the raw free list (neither active nor cached).
    size_t unassigned_pages() const { return free_list_.size(); }
    // Active + clean cached pages currently holding valid KV prefix data.
    size_t resident_pages() const { return active_pages_ + cached_pages_; }
    // Total logical page mappings across all active slots.
    size_t total_logical_pages() const { return total_logical_pages_; }
    // Exact number of physical pages saved by CoW prefix sharing across active slots.
    size_t shared_pages_saved() const {
        return total_logical_pages_ >= active_pages_ ? (total_logical_pages_ - active_pages_) : 0;
    }
    size_t bytes_used(size_t bytes_per_page) const { return active_pages_ * bytes_per_page; }
    size_t bytes_resident(size_t bytes_per_page) const { return (active_pages_ + cached_pages_) * bytes_per_page; }

    // Total logical tokens served across all active slots (can exceed max_pages * page_size via CoW sharing).
    size_t effective_tokens_served() const {
        size_t total = 0;
        for (const SlotState & st : slots_) {
            if (st.active) total += (size_t) st.n_tokens;
        }
        return total;
    }

    // Full structural self-check for unit tests and diagnostics.
    bool check_invariants() const {
        if (active_pages_ + cached_pages_ + free_list_.size() != max_pages_) return false;
        if (active_slots_ + free_slots_.size() != max_slots_) return false;

        std::vector<int32_t> computed_ref(max_pages_, 0);
        size_t logical = 0;
        size_t slots_seen = 0;
        for (const SlotState & st : slots_) {
            if (!st.active) {
                if (!st.pages.empty() || st.n_tokens != 0) return false;
                continue;
            }
            ++slots_seen;
            if (st.n_tokens < 0) return false;
            if (st.pages.size() != (size_t) pages_for_tokens(st.n_tokens)) return false;
            for (int32_t p : st.pages) {
                if (p < 0 || (size_t) p >= max_pages_) return false;
                ++computed_ref[(size_t) p];
                ++logical;
            }
        }
        if (slots_seen != active_slots_ || logical != total_logical_pages_) return false;

        std::vector<uint8_t> state(max_pages_, 0); // 1=active, 2=cached, 3=free
        size_t act = 0, cac = 0, hashed = 0;
        for (size_t i = 0; i < max_pages_; ++i) {
            const PageMeta & pm = pages_[i];
            if (pm.refcnt != computed_ref[i]) return false;
            if (pm.refcnt > 0) {
                if (pm.cached || pm.lru_prev != -1 || pm.lru_next != -1) return false;
                state[i] = 1;
                ++act;
            } else if (pm.cached) {
                if (!pm.has_hash) return false;
                state[i] = 2;
                ++cac;
            } else {
                if (pm.has_hash || pm.lru_prev != -1 || pm.lru_next != -1) return false;
                state[i] = 3;
            }
            if (pm.has_hash) {
                const auto it = hash_to_phys_.find(pm.hash);
                if (it == hash_to_phys_.end() || it->second != (int32_t) i) return false;
                ++hashed;
            }
        }
        if (act != active_pages_ || cac != cached_pages_ || hashed != hash_to_phys_.size()) return false;

        // Verify free_list_ contains every state==3 page exactly once.
        std::vector<uint8_t> seen_free(max_pages_, 0);
        for (int32_t p : free_list_) {
            if (p < 0 || (size_t) p >= max_pages_ || state[(size_t) p] != 3 || seen_free[(size_t) p]) return false;
            seen_free[(size_t) p] = 1;
        }
        for (size_t i = 0; i < max_pages_; ++i) {
            if (state[i] == 3 && !seen_free[i]) return false;
        }

        // Verify intrusive LRU list contains every state==2 page exactly once with consistent prev/next links.
        size_t lru_count = 0;
        int32_t prev = -1;
        int32_t cur = lru_head_;
        std::vector<uint8_t> seen_lru(max_pages_, 0);
        while (cur >= 0) {
            if ((size_t) cur >= max_pages_ || state[(size_t) cur] != 2 || seen_lru[(size_t) cur]) return false;
            if (pages_[(size_t) cur].lru_prev != prev) return false;
            seen_lru[(size_t) cur] = 1;
            prev = cur;
            cur = pages_[(size_t) cur].lru_next;
            ++lru_count;
            if (lru_count > max_pages_) return false;
        }
        if (prev != lru_tail_ || lru_count != cached_pages_) return false;

        // Verify free_slots_ contains every inactive slot exactly once.
        std::vector<uint8_t> seen_slot(max_slots_, 0);
        for (int s : free_slots_) {
            if (s < 0 || (size_t) s >= max_slots_ || slots_[(size_t) s].active || seen_slot[(size_t) s]) return false;
            seen_slot[(size_t) s] = 1;
        }
        return true;
    }

private:
    struct PageMeta {
        int32_t refcnt = 0;
        uint64_t hash = 0;
        bool has_hash = false;
        bool cached = false;
        int32_t lru_prev = -1;
        int32_t lru_next = -1;
    };

    struct SlotState {
        bool active = false;
        int n_tokens = 0;
        std::vector<int32_t> pages;
    };

    bool valid_slot_(int slot) const {
        return slot >= 0 && (size_t) slot < max_slots_ && slots_[(size_t) slot].active;
    }

    void lru_push_back_(int32_t p) {
        PageMeta & pm = pages_[(size_t) p];
        pm.lru_prev = lru_tail_;
        pm.lru_next = -1;
        if (lru_tail_ >= 0) pages_[(size_t) lru_tail_].lru_next = p;
        else lru_head_ = p;
        lru_tail_ = p;
    }

    void lru_remove_(int32_t p) {
        PageMeta & pm = pages_[(size_t) p];
        if (pm.lru_prev >= 0) pages_[(size_t) pm.lru_prev].lru_next = pm.lru_next;
        else lru_head_ = pm.lru_next;
        if (pm.lru_next >= 0) pages_[(size_t) pm.lru_next].lru_prev = pm.lru_prev;
        else lru_tail_ = pm.lru_prev;
        pm.lru_prev = -1;
        pm.lru_next = -1;
    }

    int32_t lru_pop_front_() {
        if (lru_head_ < 0) return -1;
        const int32_t p = lru_head_;
        lru_remove_(p);
        return p;
    }

    void unhash_page_(int32_t p) {
        PageMeta & pm = pages_[(size_t) p];
        if (!pm.has_hash) return;
        const auto it = hash_to_phys_.find(pm.hash);
        if (it != hash_to_phys_.end() && it->second == p) hash_to_phys_.erase(it);
        pm.has_hash = false;
        pm.hash = 0;
    }

    void ref_inc_(int32_t p) {
        PageMeta & pm = pages_[(size_t) p];
        if (pm.refcnt == 0) {
            if (pm.cached) {
                lru_remove_(p);
                pm.cached = false;
                --cached_pages_;
            }
            ++active_pages_;
        }
        ++pm.refcnt;
    }

    void release_mapping_(int32_t p) {
        PageMeta & pm = pages_[(size_t) p];
        --pm.refcnt;
        --total_logical_pages_;
        if (pm.refcnt == 0) {
            --active_pages_;
            if (pm.has_hash && cache_released_) {
                pm.cached = true;
                lru_push_back_(p);
                ++cached_pages_;
            } else {
                if (pm.has_hash) unhash_page_(p);
                free_list_.push_back(p);
            }
        }
    }

    int32_t alloc_page_() {
        if (!free_list_.empty()) {
            const int32_t p = free_list_.back();
            free_list_.pop_back();
            return p;
        }
        if (evict_lru_cached_pages(1) == 1) {
            const int32_t p = free_list_.back();
            free_list_.pop_back();
            return p;
        }
        return -1;
    }

    size_t max_pages_ = 0;
    size_t max_slots_ = 0;
    int page_size_ = 64;
    int page_shift_ = 6;
    bool cache_released_ = true;

    std::vector<PageMeta> pages_;
    std::vector<int32_t> free_list_;
    std::vector<SlotState> slots_;
    std::vector<int> free_slots_;
    std::unordered_map<uint64_t, int32_t> hash_to_phys_;

    int32_t lru_head_ = -1;
    int32_t lru_tail_ = -1;
    size_t active_pages_ = 0;
    size_t cached_pages_ = 0;
    size_t total_logical_pages_ = 0;
    size_t active_slots_ = 0;
};

} // namespace g9
