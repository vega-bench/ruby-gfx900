#include "ckpt.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace g9 {

CheckpointStore::CheckpointStore(std::vector<StateRegion> regions, int n_vram, size_t host_budget)
    : regions_(std::move(regions)), n_vram_(n_vram), host_budget_(host_budget) {
    for (auto & r : regions_) { per_ += r.bytes; if (r.s) n_vram_ = 0; }
    for (int i = 0; i < n_vram_; ++i) {
        void * p = nullptr;
        G9_CK(hipMalloc(&p, per_));
        free_vram_.push_back(p);
    }
}

CheckpointStore::~CheckpointStore() {
    if (moving_) (void) hipStreamSynchronize(bg_);
    moving_ = false;
    clear();
    if (bg_) (void) hipStreamDestroy(bg_);
    if (aside_) (void) hipFree(aside_);
    for (void * p : free_vram_) (void) hipFree(p);
    for (void * p : free_host_) { (void) hipHostFree(p); host_used_ -= per_; }
}

void CheckpointStore::clear() {
    discard_from(0);
}

// G9_CKPT_KEEP_PINNED (default 1): a dropped host checkpoint's pinned buffer is kept for the next one (it stays within the
// host budget). hipHostFree waits for every stream of the card, so with --edit-checkpoint / --sys-checkpoint each edit that
// dropped host checkpoints stalled the other slots and the reader. 0: freed at once (2.1.2).
static bool ckpt_keep_pinned() { static const bool on = !getenv("G9_CKPT_KEEP_PINNED") || atoi(getenv("G9_CKPT_KEEP_PINNED")) != 0; return on; }
// G9_CKPT_POOL (default 1): a new pinned checkpoint buffer only while the card's pool of pinned memory (GTT: half of the RAM,
// all cards and programs) keeps G9_PINNED_SPARE free, as the host KV does. Past that the store evicts its oldest host
// checkpoint instead: the runtime's own later pins (staging buffers, a reader's or a split's first use) abort when the pool
// is full. 0: pin up to the store's budget (2.1.2). G9_CKPT_POOL_TEST_MB: the room to assume (tests only).
static long long ckpt_pool_room() {
    if (const char * e = getenv("G9_CKPT_POOL_TEST_MB")) return atoll(e) << 20;
    return g9_pinned_room();
}
static bool ckpt_pool_on() { static const bool on = !getenv("G9_CKPT_POOL") || atoi(getenv("G9_CKPT_POOL")) != 0; return on; }
// G9_CKPT_REFRESH (default 1): a save whose prefix and ident match a kept checkpoint copies the state again. The prompt may have
// been read again since (another chat rewrote the rows in between, then this one came back): the kept bytes belong to the
// first read and the KV rows to the second, so a later restore mixed them (same token ids, different last bits; PR 17's
// class). 0: only moved to the front (2.1.2).
static bool ckpt_refresh() { static const bool on = !getenv("G9_CKPT_REFRESH") || atoi(getenv("G9_CKPT_REFRESH")) != 0; return on; }

void CheckpointStore::say(int what, const char * text) {
    if (said_ & (1u << what)) return;
    said_ |= 1u << what;
    fprintf(stderr, "g9 checkpoints: %s (%.0f MB a checkpoint, %.0f of %.0f MB host budget used; shown once)\n", text,
            per_ / 1048576.0, host_used_ / 1048576.0, host_budget_ / 1048576.0);
}

bool CheckpointStore::background(size_t keep_free) {
    if (aside_) return true;
    for (auto & r : regions_) if (r.s) return false;
    size_t avail = 0, total = 0;
    if (hipMemGetInfo(&avail, &total) != hipSuccess || avail < per_ + keep_free) return false;
    if (hipMalloc(&aside_, per_) != hipSuccess) { (void) hipGetLastError(); aside_ = nullptr; return false; }
    G9_CK(hipStreamCreate(&bg_));
    return true;
}

void CheckpointStore::settle() const {
    if (!moving_) return;
    G9_CK(hipStreamSynchronize(bg_));
    moving_ = false;
}

void CheckpointStore::discard_from(size_t first_length) {
    if (!ckpt_keep_pinned()) settle();   // else its buffer is only written again by a save, which waits
    items_.remove_if([&](const Item & it) {
        if (it.prefix.size() < first_length) return false;
        if (it.vram) free_vram_.push_back(it.vram);
        if (it.host) {
            if (ckpt_keep_pinned()) free_host_.push_back(it.host);
            else { (void) hipHostFree(it.host); host_used_ -= per_; }
        }
        return true;
    });
}

void CheckpointStore::copy_out(void * dst, hipMemcpyKind k, hipStream_t s) {
    uint8_t * d = (uint8_t *) dst;
    for (auto & r : regions_) { G9_CK(hipMemcpyAsync(d, r.dev, r.bytes, k, r.s ? r.s : s)); d += r.bytes; }
}

void CheckpointStore::copy_in(const void * src, hipMemcpyKind k, hipStream_t s) {
    const uint8_t * p = (const uint8_t *) src;
    for (auto & r : regions_) { G9_CK(hipMemcpyAsync(r.dev, p, r.bytes, k, r.s ? r.s : s)); p += r.bytes; }
}

void CheckpointStore::sync_all(hipStream_t s) {
    G9_CK(hipStreamSynchronize(s));
    for (auto & r : regions_) if (r.s) G9_CK(hipStreamSynchronize(r.s));
}

void * CheckpointStore::alloc_host() {
    if (!free_host_.empty()) { void * p = free_host_.back(); free_host_.pop_back(); return p; }
    if (per_ > host_budget_ - host_used_) { say(0, "host budget full: the oldest host checkpoint makes room (G9_CKPT_HOST_MB sets the budget)"); return nullptr; }
    if (ckpt_pool_on()) {
        const long long room = ckpt_pool_room();
        if (room >= 0 && room < (long long) per_ + G9_PINNED_SPARE) {
            say(1, "the pool of pinned memory is nearly full: the oldest host checkpoint makes room instead of a new pin");
            return nullptr;
        }
    }
    void * p = nullptr;
    const hipError_t err = hipHostMalloc(&p, per_);
    if (err == hipErrorOutOfMemory) {
        (void) hipGetLastError();
        say(2, "pinned host memory refused (cgroup or driver limit): the oldest host checkpoint makes room");
        return nullptr;   // the cgroup or driver may allow less than our cache budget
    }
    G9_CK(err);
    host_used_ += per_;
    return p;
}

// a host buffer: a new one, or with the budget spent that of the least recently used host checkpoint, which is dropped (one
// used after `older_than` is kept). Null: none.
void * CheckpointStore::take_host(const Item * older_than) {
    if (void * p = alloc_host()) return p;
    for (const bool kept : {false, true})   // those to keep only when there is no other
        for (auto it = items_.end(); it != items_.begin();) {
            if (&*--it == older_than) break;
            if (!it->host || it->keep != kept) continue;
            void * p = it->host;
            items_.erase(it);
            return p;
        }
    return nullptr;
}

void CheckpointStore::mark_kept() {
    items_.front().keep = true;
    int n = 0;
    for (auto & it : items_) if (it.keep && ++n > KEEP) it.keep = false;
}

void CheckpointStore::save(const std::vector<int32_t> & prefix, hipStream_t s, const std::string & ident, bool before_tail, bool keep) {
    settle();
    // Refresh only if the state belongs to the same tokens and image spans.
    for (auto it = items_.begin(); it != items_.end(); ++it)
        if (it->prefix == prefix && it->ident == ident) {
            if (!before_tail) it->before_tail = false;
            items_.splice(items_.begin(), items_, it);
            if (keep) mark_kept();
            if (ckpt_refresh()) {
                if (it->vram) copy_out(it->vram, hipMemcpyDeviceToDevice, s);
                else if (it->host) { copy_out(it->host, hipMemcpyDeviceToHost, s); sync_all(s); }
            }
            return;
        }
    Item item;
    if (before_tail) {   // the previous before-tail checkpoint: replaced in its own buffer
        auto old = std::find_if(items_.begin(), items_.end(), [](const Item & i) { return i.before_tail; });
        if (old != items_.end()) { item = std::move(*old); items_.erase(old); }
    }
    item.prefix = prefix;
    item.ident = ident;
    item.before_tail = before_tail;
    item.keep = false;
    if (!item.vram && !item.host && free_vram_.empty() && !items_.empty()) {
        // demote the least recently used VRAM checkpoint to host (or drop it when no older one can make room there)
        for (auto it = items_.end(); it != items_.begin();) {
            if (!(--it)->vram) continue;
            it->host = take_host(&*it);
            free_vram_.push_back(it->vram);
            if (it->host) {
                G9_CK(hipMemcpyAsync(it->host, it->vram, per_, hipMemcpyDeviceToHost, s));
                G9_CK(hipStreamSynchronize(s));
                it->vram = nullptr;
            } else items_.erase(it);
            break;
        }
    }
    if (!item.vram && !item.host) {
        if (!free_vram_.empty()) { item.vram = free_vram_.back(); free_vram_.pop_back(); }
        else item.host = take_host();
    }
    if (item.vram) {
        copy_out(item.vram, hipMemcpyDeviceToDevice, s);
    } else if (item.host) {
        if (aside_) {
            copy_out(aside_, hipMemcpyDeviceToDevice, s);
            sync_all(s);   // as before: the state is taken when save() returns, whatever other streams write next
            G9_CK(hipMemcpyAsync(item.host, aside_, per_, hipMemcpyDeviceToHost, bg_));
            moving_ = true;
        } else {
            copy_out(item.host, hipMemcpyDeviceToHost, s);
            sync_all(s);
        }
    } else {
        say(3, "no room for a checkpoint anywhere: it is not kept, so this prefix will be read again");
        return;   // no room anywhere
    }
    items_.push_front(std::move(item));
    if (keep) mark_kept();
}

size_t CheckpointStore::restore_longest(const std::vector<int32_t> & tokens, hipStream_t s) {
    return restore_longest(tokens, s, [](const std::vector<int32_t> &, const std::string & id) { return id.empty(); });
}

size_t CheckpointStore::restore_longest(const std::vector<int32_t> & tokens, hipStream_t s,
                                        const std::function<bool(const std::vector<int32_t> &, const std::string &)> & accept) {
    settle();
    auto best = items_.end();
    for (auto it = items_.begin(); it != items_.end(); ++it) {
        const auto & p = it->prefix;
        if (p.size() > tokens.size() || (best != items_.end() && p.size() <= best->prefix.size())) continue;
        if (std::equal(p.begin(), p.end(), tokens.begin()) && accept(p, it->ident)) best = it;
    }
    if (best == items_.end()) return 0;
    if (best->vram) copy_in(best->vram, hipMemcpyDeviceToDevice, s);
    else { copy_in(best->host, hipMemcpyHostToDevice, s); sync_all(s); }
    const size_t n = best->prefix.size();
    items_.splice(items_.begin(), items_, best);
    return n;
}

} // namespace g9

namespace g9 {

size_t CheckpointStore::longest(const std::vector<int32_t> & tokens) const {
    return longest(tokens, [](const std::vector<int32_t> &, const std::string & id) { return id.empty(); });
}

size_t CheckpointStore::longest(const std::vector<int32_t> & tokens,
                                const std::function<bool(const std::vector<int32_t> &, const std::string &)> & accept) const {
    size_t best = 0;
    for (const auto & it : items_) {
        const auto & p = it.prefix;
        if (p.size() > tokens.size() || p.size() <= best) continue;
        if (std::equal(p.begin(), p.end(), tokens.begin()) && accept(p, it.ident)) best = p.size();
    }
    return best;
}

void CheckpointStore::each_prefix_of(const std::vector<int32_t> & tokens, size_t min_len, size_t max_len,
                                     const std::function<void(size_t, const void *, bool)> & f) const {
    settle();
    for (const auto & it : items_) {
        const auto & p = it.prefix;
        if (!it.ident.empty() || p.size() <= min_len || p.size() > max_len || p.size() > tokens.size()) continue;
        if (!std::equal(p.begin(), p.end(), tokens.begin())) continue;
        if (it.vram) f(p.size(), it.vram, false);
        else if (it.host) f(p.size(), it.host, true);
    }
}

// ---------------------------------------------------------------- ConvArchive

static uint64_t fnv64(const int32_t * t, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= (uint32_t) t[i]; h *= 1099511628211ull; }
    return h;
}
static constexpr size_t HASH_N = 64;   // tokens the quick-reject hash covers

ConvArchive::ConvArchive(size_t budget, size_t state_bytes) : budget_(budget), per_(state_bytes) {}

ConvArchive::~ConvArchive() {
    for (auto & e : items_) { give(e.rows); for (auto & p : e.pts) give(p.second); }
    items_.clear();
    for (uint8_t * p : free_) (void) hipHostFree(p);
}

void ConvArchive::give(Chunks & c) {
    for (uint8_t * p : c.c) { free_.push_back(p); used_ -= chunk_; }
    c.c.clear();
    c.bytes = 0;
}

bool ConvArchive::take(size_t bytes, Chunks & out) {
    const size_t need = (bytes + chunk_ - 1) / chunk_;
    if ((out.c.size() + need) * chunk_ > budget_) return false;
    while (used_ + need * chunk_ > budget_ && !items_.empty()) {   // the least recently used conversations go first
        Entry & e = items_.back();
        give(e.rows);
        for (auto & p : e.pts) give(p.second);
        items_.pop_back();
    }
    if (used_ + need * chunk_ > budget_) return false;
    for (size_t i = 0; i < need; ++i) {
        uint8_t * p = nullptr;
        if (!free_.empty()) { p = free_.back(); free_.pop_back(); }
        else {
            if (ckpt_pool_on()) {   // G9_CKPT_POOL: as CheckpointStore::alloc_host
                const long long room = ckpt_pool_room();
                if (room >= 0 && room < (long long) chunk_ + G9_PINNED_SPARE) {
                    static bool said = false;
                    if (!said) { said = true; fprintf(stderr, "g9 chat resume: the pool of pinned memory is nearly full: a conversation is not kept (shown once)\n"); }
                    return false;
                }
            }
            const hipError_t err = hipHostMalloc((void **) &p, chunk_);
            if (err == hipErrorOutOfMemory) { (void) hipGetLastError(); return false; }   // the caller gives back what it took
            G9_CK(err);
            pinned_ += chunk_;
        }
        out.c.push_back(p);
        used_ += chunk_;
    }
    out.bytes += bytes;
    return true;
}

void ConvArchive::copy(Chunks & c, size_t off, const void * src, size_t bytes, hipMemcpyKind k, hipStream_t s) {
    const uint8_t * p = (const uint8_t *) src;
    while (bytes) {
        const size_t ci = off / chunk_, co = off % chunk_, n = std::min(bytes, chunk_ - co);
        if (k == hipMemcpyHostToHost) memcpy(c.c[ci] + co, p, n);
        else G9_CK(hipMemcpyAsync(c.c[ci] + co, p, n, k, s));
        p += n; off += n; bytes -= n;
    }
}

void ConvArchive::copy_back(const Chunks & c, size_t off, void * dst, size_t bytes, hipStream_t s) const {
    uint8_t * p = (uint8_t *) dst;
    while (bytes) {
        const size_t ci = off / chunk_, co = off % chunk_, n = std::min(bytes, chunk_ - co);
        G9_CK(hipMemcpyAsync(p, c.c[ci] + co, n, hipMemcpyHostToDevice, s));
        p += n; off += n; bytes -= n;
    }
}

bool ConvArchive::put(const std::vector<int32_t> & tokens, const std::vector<StateRegion> & rows, const std::vector<Point> & pts, hipStream_t s,
                      const std::vector<StateRegion> & live) {
    size_t n = 0;
    for (auto & p : pts) n = std::max(n, p.n);
    if (!n || n > tokens.size() || rows.empty()) return false;
    size_t rb = 0;
    for (auto & r : rows) rb += r.bytes;
    const auto chunks = [&](size_t b) { return (b + chunk_ - 1) / chunk_; };
    if ((chunks(rb) + pts.size() * chunks(per_)) * chunk_ > budget_) return false;   // never fits: keep what is there
    size_t lb = 0;
    for (auto & r : live) lb += r.bytes;
    for (auto & p : pts) if (!p.src && lb != per_) return false;                    // live regions that are not one state
    for (auto it = items_.begin(); it != items_.end();) {   // a conversation this one extends (or repeats)
        if (it->tokens.size() <= n && std::equal(it->tokens.begin(), it->tokens.end(), tokens.begin())) {
            give(it->rows);
            for (auto & p : it->pts) give(p.second);
            it = items_.erase(it);
        } else ++it;
    }
    Entry e;
    e.id = next_id_++;
    e.tokens.assign(tokens.begin(), tokens.begin() + n);
    e.hash = fnv64(e.tokens.data(), std::min(n, HASH_N));
    rb = 0;
    for (auto & r : rows) { e.row_off.push_back(rb); rb += r.bytes; }
    auto fail = [&] { give(e.rows); for (auto & p : e.pts) give(p.second); return false; };
    if (!take(rb, e.rows)) return fail();
    for (size_t i = 0; i < rows.size(); ++i) copy(e.rows, e.row_off[i], rows[i].dev, rows[i].bytes, hipMemcpyDeviceToHost, s);
    for (auto & p : pts) {
        e.pts.emplace_back(p.n, Chunks{});
        if (!take(per_, e.pts.back().second)) { G9_CK(hipStreamSynchronize(s)); return fail(); }
        if (p.src) { copy(e.pts.back().second, 0, p.src, per_, p.host ? hipMemcpyHostToHost : hipMemcpyDeviceToHost, s); continue; }
        size_t off = 0;
        for (auto & r : live) { copy(e.pts.back().second, off, r.dev, r.bytes, hipMemcpyDeviceToHost, s); off += r.bytes; }
    }
    G9_CK(hipStreamSynchronize(s));
    items_.push_front(std::move(e));
    return true;
}

size_t ConvArchive::find(const std::vector<int32_t> & T, size_t max_n, Ref & ref) const {
    size_t best = 0;
    const uint64_t th = T.size() >= HASH_N ? fnv64(T.data(), HASH_N) : 0;
    for (const auto & e : items_) {
        if (e.tokens.size() >= HASH_N && (T.size() < HASH_N || e.hash != th)) continue;
        const size_t lim = std::min(e.tokens.size(), T.size());
        const size_t lcp = (size_t) (std::mismatch(e.tokens.begin(), e.tokens.begin() + lim, T.begin()).first - e.tokens.begin());
        for (size_t k = 0; k < e.pts.size(); ++k) {
            const size_t n = e.pts[k].first;
            if (n <= best || n > lcp || n > max_n) continue;
            best = n; ref.entry = e.id; ref.point = (int) k;
        }
    }
    return best;
}

void ConvArchive::load(const Ref & ref, const std::vector<StateRegion> & rows, const std::vector<StateRegion> & state, hipStream_t s) {
    auto it = std::find_if(items_.begin(), items_.end(), [&](const Entry & e) { return e.id == ref.entry; });
    if (it == items_.end() || ref.point < 0 || ref.point >= (int) it->pts.size() || rows.size() != it->row_off.size())
        throw std::runtime_error("chat resume: archive entry gone");
    for (size_t i = 0; i < rows.size(); ++i) {
        const size_t room = (i + 1 < rows.size() ? it->row_off[i + 1] : it->rows.bytes) - it->row_off[i];
        if (rows[i].bytes > room) throw std::runtime_error("chat resume: rows past the kept ones");
        copy_back(it->rows, it->row_off[i], rows[i].dev, rows[i].bytes, s);
    }
    size_t off = 0;
    for (auto & r : state) { copy_back(it->pts[ref.point].second, off, r.dev, r.bytes, s); off += r.bytes; }
    if (off != per_) throw std::runtime_error("chat resume: state size");
    G9_CK(hipStreamSynchronize(s));
    items_.splice(items_.begin(), items_, it);
}

} // namespace g9
