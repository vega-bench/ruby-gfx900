// Run with a HIP device. Each state word summarizes exactly the tokens fed so far.
#include "ckpt.h"
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <stdexcept>

using namespace g9;

static uint32_t digest(uint32_t state, const std::vector<int32_t> & tokens, int a, int e) {
    while (a < e) state = state * 16777619u ^ (uint32_t) tokens[a++];
    return state;
}

static void check(bool ok, const char * what) {
    if (!ok) throw std::runtime_error(what);
}

static bool g_background = false;   // every session's store copies to the host in the background

struct Session {
    uint32_t * device = nullptr;
    std::vector<int32_t> current;
    CheckpointStore store;
    Session(int slots, size_t host_budget) : store({{allocate(), sizeof(uint32_t)}}, slots, host_budget) {
        if (g_background) check(store.background(0), "no background copy");
    }
    ~Session() { G9_CK(hipFree(device)); }

    uint32_t * allocate() {
        void * p = nullptr;
        G9_CK(hipMalloc(&p, sizeof(*device)));
        device = static_cast<uint32_t *>(p);
        return device;
    }

    int prompt(const std::vector<int32_t> & tokens, int sys_cut = 0, bool tail_cut = true) {
        size_t common = std::mismatch(current.begin(), current.end(), tokens.begin(), tokens.end()).first - current.begin();
        common = std::min(common, tokens.size() - 1);
        const int reused = (int) store.restore_longest({tokens.begin(), tokens.begin() + common}, nullptr);
        uint32_t state = 0;
        if (reused) G9_CK(hipMemcpy(&state, device, sizeof(state), hipMemcpyDeviceToHost));
        check(state == digest(0, tokens, 0, reused), "restored state belongs to a different prefix");
        int pos = reused;
        auto feed = [&](int a, int e) {
            check(pos == a && e > a, "skipped, repeated or empty prefill range");
            check(!(a && tokens[a - 1] < 0 && tokens[a] < 0), "cut an image");
            state = digest(state, tokens, a, e);
            G9_CK(hipMemcpy(device, &state, sizeof(state), hipMemcpyHostToDevice));
            pos = e;
        };
        store.prefill(tokens, reused, nullptr, feed, [] {}, {}, sys_cut, tail_cut);
        feed(pos, (int) tokens.size());
        check(state == digest(0, tokens, 0, tokens.size()), "warm continuation differs from cold");
        current = tokens;
        // The generated suffix advances the model beyond the saved prompt.
        current.push_back(123456);
        return reused;
    }
};

// The full-attention rows belong to the current branch. A checkpoint from an older
// branch can have the same token IDs even though prefill rebuilt its rows in different chunks.
static void test_recomputed_prefix(int device_slots, size_t host_budget) {
    Session s(device_slots, host_budget);
    std::vector<int32_t> first(521, 7), other(441, 7), longer(530, 7);
    first[520] = 8;
    other[300] = 9;
    check(s.prompt(first) == 0, "first branch");               // saves 384 and 520
    check(s.prompt(other) == 0, "second branch");              // saves 256 and 440
    check(s.prompt(longer) == 256, "recompute from 256");      // saves 384 and 529
    longer[520] = 10;
    check(s.prompt(longer) == 384, "restored an old checkpoint over recomputed KV rows");
}

// the host budget is spent: the least recently used checkpoint goes, never the one being saved (issue 35: a store with no
// VRAM slots, as on a layer split, kept its first ones and silently dropped every later one)
static void test_full_host(int device_slots, int host_slots) {
    Session s(device_slots, host_slots * sizeof(uint32_t));
    const int keep = device_slots + host_slots;
    auto chat = [](int c) { return std::vector<int32_t>(300, 100 + c); };
    auto restored = [&](int c) {   // the state word of chat c, or 0 when it is not kept
        uint32_t v = 0;
        if (s.store.restore_longest(chat(c), nullptr)) G9_CK(hipMemcpy(&v, s.device, sizeof(v), hipMemcpyDeviceToHost));
        return v;
    };
    for (int c = 0; c < keep + 5; ++c) {
        const uint32_t v = 1000 + c;
        G9_CK(hipMemcpy(s.device, &v, sizeof(v), hipMemcpyHostToDevice));
        s.store.save(chat(c), nullptr);
        check(restored(c) == v, "the newest checkpoint was dropped");
        check((int) s.store.count() == std::min(c + 1, keep), "checkpoints kept");
    }
    for (int c = 0; c < keep + 5; ++c) check(restored(c) == (c < 5 ? 0u : 1000u + c), "not the oldest ones went");
}

// --sys-checkpoint: a checkpoint where the shared system part ends, so a new conversation restores there
static void test_sys_cut() {
    for (bool tail : {false, true}) {
        Session s(2, 64);   // with the tail cut, 3 checkpoints: the sys one spills to host
        std::vector<int32_t> a(9000), b;
        std::iota(a.begin(), a.end(), 3);
        b = a;
        for (size_t i = 5000; i < b.size(); ++i) b[i] = 77 + (int32_t) i;   // the first user message differs
        b.resize(8500);
        check(s.prompt(a, 4990, tail) == 0, "sys: cold");
        check(s.prompt(b, 4990, tail) == 4990, "sys: new conversation restores at the system part's end");
        check(s.prompt(a, 4990, tail) == 4990, "sys: back to the first (its tail was rewritten)");
    }
}

// save(keep): the newest CheckpointStore::KEEP of these outlast ordinary checkpoints when the host budget is spent; an older one
// goes as any other does, and with nothing else left the store still finds room
static void test_kept() {
    Session s(0, 4 * sizeof(uint32_t));
    auto chat = [](int c) { return std::vector<int32_t>(300, 100 + c); };
    auto save = [&](int c, bool keep) { s.store.save(chat(c), nullptr, {}, false, keep); };
    auto has = [&](int c) { return s.store.longest(chat(c)) == 300; };
    for (int c = 0; c < 3; ++c) save(c, true);        // 0 is one too many
    for (int c = 3; c < 9; ++c) save(c, false);
    check(!has(0) && has(1) && has(2), "kept: not the newest two stayed");
    check(has(7) && has(8) && !has(6), "kept: not the newest ordinary ones stayed");
    Session t(0, sizeof(uint32_t));                    // room for one
    t.store.save(chat(1), nullptr, {}, false, true);
    t.store.save(chat(2), nullptr);
    check(t.store.longest(chat(2)) == 300 && t.store.count() == 1, "kept: the newest checkpoint found no room");
}

// chat resume: a conversation a slot lets go, kept with its KV rows; restored on another "slot"
static void test_archive() {
    const size_t MB = (size_t) 1 << 20, ROWS = 4096;
    int32_t * kv = nullptr;
    uint32_t * st = nullptr;
    G9_CK(hipMalloc((void **) &kv, ROWS * 4));
    G9_CK(hipMalloc((void **) &st, 4));
    auto fill = [&](const std::vector<int32_t> & t, size_t n) {
        std::vector<int32_t> rows(n);
        for (size_t i = 0; i < n; ++i) rows[i] = t[i] * 31 + (int32_t) i;
        G9_CK(hipMemcpy(kv, rows.data(), n * 4, hipMemcpyHostToDevice));
        uint32_t d = digest(0, t, 0, (int) n);
        G9_CK(hipMemcpy(st, &d, 4, hipMemcpyHostToDevice));
    };
    auto verify = [&](const std::vector<int32_t> & t, size_t n) {
        std::vector<int32_t> rows(n);
        G9_CK(hipMemcpy(rows.data(), kv, n * 4, hipMemcpyDeviceToHost));
        for (size_t i = 0; i < n; ++i) check(rows[i] == t[i] * 31 + (int32_t) i, "archive: KV row differs");
        uint32_t d = 0;
        G9_CK(hipMemcpy(&d, st, 4, hipMemcpyDeviceToHost));
        check(d == digest(0, t, 0, (int) n), "archive: state differs");
    };
    auto conv = [](int32_t k, size_t n) { std::vector<int32_t> t(n); for (size_t i = 0; i < n; ++i) t[i] = k * 1000 + (int32_t) (i % 977); return t; };
    // a checkpoint state copied out of the device into a host buffer, as CheckpointStore keeps it
    auto put = [&](ConvArchive & ar, const std::vector<int32_t> & t, size_t n) {
        fill(t, n);
        const uint32_t h = digest(0, t, 0, (int) (n / 2));
        return ar.put(t, {{kv, n * 4}}, {{n, st, false}, {n / 2, &h, true}}, nullptr);   // a device and a host checkpoint
    };
    {
        ConvArchive ar(96 * MB, 4);
        const auto a = conv(1, 3000), b = conv(2, 2500);
        check(put(ar, a, 2000), "archive: put a");
        fill(b, 2500);   // another conversation overwrites the slot
        auto ta = a; ta.push_back(9);
        ConvArchive::Ref r;
        check(ar.find(ta, ta.size() - 1, r) == 2000, "archive: longest point of a");
        ar.load(r, {{kv, 2000 * 4}}, {{st, 4}}, nullptr);
        verify(a, 2000);
        check(ar.find(ta, 1500, r) == 1000, "archive: shorter point under max_n");
        ar.load(r, {{kv, 1000 * 4}}, {{st, 4}}, nullptr);
        verify(a, 1000);
        auto tb = b; tb[10] = -1;
        check(ar.find(tb, tb.size() - 1, r) == 0, "archive: another conversation matched");
        check(ar.find(std::vector<int32_t>(a.begin(), a.begin() + 999), 998, r) == 0, "archive: a point past the prompt");
        check(put(ar, a, 2900) && ar.entries() == 1, "archive: an extended conversation replaces the shorter one");
        check(ar.find(ta, ta.size() - 1, r) == 2900, "archive: the extended entry");
        fill(a, 2950);   // the live state (no checkpoint) past the last checkpoint, from the state regions
        check(ar.put(a, {{kv, 2950 * 4}}, {{2900, st, false}, {2950, nullptr, false}}, nullptr, {{st, 4}}), "archive: live point");
        fill(b, 2500);
        check(ar.find(ta, ta.size() - 1, r) == 2950, "archive: the live point is the longest");
        ar.load(r, {{kv, 2950 * 4}}, {{st, 4}}, nullptr);
        verify(a, 2950);
        check(!ar.put(a, {{kv, 2960 * 4}}, {{2960, nullptr, false}}, nullptr, {{st, 2}}) && ar.entries() == 1,
              "archive: live regions that are not one state");
    }
    {   // the budget: three entries of 3 chunks (rows + 2 states) each in 7 chunks: the least recently used goes
        ConvArchive ar(7 * 32 * MB, 4);
        const auto a = conv(3, 1000), b = conv(4, 1000), c = conv(5, 1000);
        ConvArchive::Ref r;
        check(put(ar, a, 900) && put(ar, b, 900), "archive: two fit");
        check(ar.find(a, 999, r) == 900, "archive: a kept");
        ar.load(r, {{kv, 900 * 4}}, {{st, 4}}, nullptr);   // a is now the most recently used
        check(put(ar, c, 900) && ar.entries() == 2, "archive: third evicts one");
        check(ar.find(b, 999, r) == 0 && ar.find(a, 999, r) == 900 && ar.find(c, 999, r) == 900, "archive: LRU order");
        check(!ar.put(c, {{kv, 300 * MB}}, {{900, st, false}}, nullptr), "archive: larger than the budget");
        check(ar.entries() == 2 && ar.find(c, 999, r) == 900, "archive: a put that cannot fit drops nothing");
    }
    G9_CK(hipFree(kv));
    G9_CK(hipFree(st));
}

// The server's default read (no --edit-checkpoint): restore within the shared prefix, then (G9_CKPT_DROP_PAST, `drop`) drop
// the checkpoints past it, read the rest in one range, checkpoint at N - 1. The KV rows remember which read wrote them; the
// state word is a digest of the rows it was computed over, so a checkpoint restored over rows of a later read is caught even
// for the same token ids (audit 12-16 findings 7 and 8; G9_CKPT_REFRESH copies again on a repeated save).
static void test_server_path(bool drop, int device_slots, size_t host_budget) {
    Session s(device_slots, host_budget);
    std::vector<uint32_t> rows(4096, 0);
    uint32_t reads = 0;
    auto over = [&](size_t n) { uint32_t h = 0; for (size_t i = 0; i < n; ++i) h = h * 16777619u ^ rows[i]; return h; };
    std::vector<int32_t> cur;
    auto read = [&](const std::vector<int32_t> & T) {
        const size_t N = T.size();
        size_t L = std::mismatch(cur.begin(), cur.end(), T.begin(), T.end()).first - cur.begin();
        uint32_t state = 0;
        G9_CK(hipMemcpy(&state, s.device, sizeof(state), hipMemcpyDeviceToHost));
        if (L < cur.size() || L >= N) {
            L = s.store.restore_longest({T.begin(), T.begin() + std::min(L, N - 1)}, nullptr);
            state = 0;
            if (L) G9_CK(hipMemcpy(&state, s.device, sizeof(state), hipMemcpyDeviceToHost));
            check(state == over(L), "server path: a checkpoint restored over KV rows another read wrote");
        }
        if (drop) s.store.drop_after(L);
        ++reads;
        auto feed = [&](size_t a, size_t e) {
            for (size_t i = a; i < e; ++i) rows[i] = reads * 100000u + (uint32_t) T[i];
            state = over(e);
            G9_CK(hipMemcpy(s.device, &state, sizeof(state), hipMemcpyHostToDevice));
        };
        if (L < N - 1) { feed(L, N - 1); s.store.save({T.begin(), T.end() - 1}, nullptr); }
        feed(std::max(L, N - 1), N);
        cur = T;
        cur.push_back(424242);   // the reply
        rows[N] = reads * 100000u + 424242u;
        return L;
    };
    std::vector<int32_t> a(1000), b;
    std::iota(a.begin(), a.end(), 1);
    b = a;
    for (size_t i = 500; i < 900; ++i) b[i] = 50000 + (int32_t) i;
    b.resize(900);
    read(a);
    read(b);                                   // another chat rewrites rows 500 on
    read(a);                                   // a again: read whole (nothing kept within 500), checkpoint at 999 again
    check(read(a) == 999, "server path: the regenerate restores at 999");   // checked against the rows of the second read
    if (drop) {   // the orphans went: b's checkpoint is not kept past the read that rewrote its rows
        check(s.store.longest(b) == 0, "server path: a checkpoint past the shared prefix was kept");
    }
}

// The background copy with a state large enough to be on its way for some ms: the caller writes the next state right behind a save,
// saves again, restores, drops and frees while a copy runs. Every restore must give the state of its own save.
static void test_background_copy() {
#ifdef G9_SHIM_COUNTS
    const size_t n = (size_t) 1 << 16;    // the shim's streams copy as late as they can
#else
    const size_t n = (size_t) 32 << 20;   // words: 128 MB
#endif
    uint32_t * d = nullptr;
    G9_CK(hipMalloc((void **) &d, n * 4));
    std::vector<uint32_t> out(n);
    auto put = [&](uint32_t v) { G9_CK(hipMemsetD32((hipDeviceptr_t) d, (int) v, n)); };
    auto holds = [&](uint32_t v) {
        G9_CK(hipMemcpy(out.data(), d, n * 4, hipMemcpyDeviceToHost));
        return std::all_of(out.begin(), out.end(), [&](uint32_t x) { return x == v; });
    };
    auto chat = [](int c) { return std::vector<int32_t>(300, 100 + c); };
    for (int slots : {0, 1}) {
        CheckpointStore store({{d, n * 4}}, slots, 3 * n * 4);
        check(store.background(0), "background: no room for the copy on the card");
        for (int c = 0; c < 6; ++c) { put(1000 + c); store.save(chat(c), nullptr); }   // back to back, buffers are taken over
        put(1);
        for (int c = 5; c >= 3 - slots; --c) {
            check(store.restore_longest(chat(c), nullptr) == 300 && holds(1000 + c), "background: another state came back");
            put(2);
        }
        put(7); store.save(chat(7), nullptr); put(8);
        check(store.restore_longest(chat(7), nullptr) == 300 && holds(7), "background: restored before the copy was done");
        put(9); store.save(chat(9), nullptr);
        store.drop_after(0);   // while the copy runs
        check(store.count() == 0, "background: a dropped checkpoint is still there");
        put(10); store.save(chat(10), nullptr);   // and the store goes with a copy on its way
    }
    G9_CK(hipFree(d));
}

#ifdef G9_SHIM_COUNTS   // the CPU shim (tests/ckpt-image/hip_shim) counts pins: audit 12-16 cases
// G9_CKPT_POOL: with the pool of pinned memory nearly full the store pins nothing more and evicts its oldest host checkpoint;
// the newest is always kept
static void test_pool() {
    setenv("G9_CKPT_POOL_TEST_MB", "0", 1);
    {
        Session s(2, 8 * sizeof(uint32_t));
        const int a0 = g_shim_host_allocs;
        for (int c = 0; c < 6; ++c) {
            const uint32_t v = 500 + c;
            G9_CK(hipMemcpy(s.device, &v, sizeof(v), hipMemcpyHostToDevice));
            s.store.save(std::vector<int32_t>(50, 10 + c), nullptr);
            uint32_t r = 0;
            check(s.store.restore_longest(std::vector<int32_t>(50, 10 + c), nullptr) == 50, "pool: the newest checkpoint was dropped");
            G9_CK(hipMemcpy(&r, s.device, sizeof(r), hipMemcpyDeviceToHost));
            check(r == v, "pool: wrong state");
        }
        check(g_shim_host_allocs == a0, "pool: pinned past the pool's spare");
        check(s.store.count() == 2, "pool: only the VRAM checkpoints fit");
    }
    unsetenv("G9_CKPT_POOL_TEST_MB");
    {   // a refused pin (PR 16's cgroup case): the store keeps working with what it has
        Session s(1, 8 * sizeof(uint32_t));
        for (int c = 0; c < 3; ++c) s.store.save(std::vector<int32_t>(40, 20 + c), nullptr);
        g_shim_host_fail = 100;
        for (int c = 3; c < 9; ++c) {
            s.store.save(std::vector<int32_t>(40, 20 + c), nullptr);
            check(s.store.restore_longest(std::vector<int32_t>(40, 20 + c), nullptr) == 40, "refused pin: newest dropped");
        }
        g_shim_host_fail = 0;
    }
}
// G9_CKPT_KEEP_PINNED: edits drop host checkpoints; their buffers are reused, never freed while the store lives
static void test_keep_pinned() {
    const int f0 = g_shim_host_frees;
    int a0 = 0;
    {
        Session s(1, 4 * sizeof(uint32_t));
        std::vector<int32_t> t(2000);
        std::iota(t.begin(), t.end(), 5);
        for (int k = 0; k < 20; ++k) {
            auto e = t;
            e[1990 - k] = 99 + k;            // an edit of the tail
            if (k % 3 == 0) e[600 + k] = 7;  // now and then further back: host checkpoints past it are dropped
            s.prompt(e);
            if (k == 0) a0 = g_shim_host_allocs;
        }
        check(g_shim_host_frees == f0, "keep pinned: a host buffer was freed during edits");
        check(g_shim_host_allocs - a0 <= 4, "keep pinned: more pins than the host budget holds");
    }
    check(g_shim_host_frees > f0, "keep pinned: the store's destructor freed nothing");
}
#endif

static void test_all() {
    // the drop alone is enough; without it the repeated save must copy (G9_CKPT_REFRESH=0 fails the second pair)
    test_server_path(true, 2, 64);
    test_server_path(true, 0, 64);
    test_server_path(false, 2, 64);
    test_server_path(false, 0, 64);
    test_sys_cut();
    test_kept();
    test_archive();
    test_full_host(0, 6);
    test_full_host(2, 4);
    test_full_host(3, 0);
    test_recomputed_prefix(4, 0);
    test_recomputed_prefix(1, 64);
    for (size_t host_budget : {size_t(0), size_t(64)}) {
        Session s(2, host_budget);
        std::vector<int32_t> tokens(19874);
        std::iota(tokens.begin(), tokens.end(), 7);
        check(s.prompt(tokens) == 0, "cold prompt");
        check(s.prompt(tokens) == 19873, "identical prompt");
        auto edited = tokens;
        edited[19854] = 123;
        check(s.prompt(edited) == 19712, "Qwen4 edited tail");
        check(s.prompt(tokens) == 19712, "returned to an overwritten branch");
        check(s.prompt(edited) == 19712, "second branch edit");
        edited.push_back(333);
        check(s.prompt(edited) == 19873, "appended turn");
        std::fill(tokens.begin(), tokens.end(), 12);
        tokens.resize(18453);
        check(s.prompt(tokens) == 0, "unrelated prompt reused stale KV");
        tokens[18438] = 123;
        check(s.prompt(tokens) == 18304, "Inkling edited tail");
        tokens.resize(547);
        std::iota(tokens.begin(), tokens.end(), 1);
        s.prompt(tokens);
        tokens.resize(651);
        tokens[460] = 123;
        check(s.prompt(tokens) == 384, "short working log edit");
        tokens.resize(1);
        check(s.prompt(tokens) == 0, "one token must produce fresh logits");
        s.store.clear();
        check(s.store.count() == 0, "clear retained an entry");
        tokens.resize(500, 13);
        std::fill(tokens.begin() + 220, tokens.begin() + 320, -5);
        s.prompt(tokens);  // nominal checkpoint 256 falls inside the image
        tokens[410] = 44;
        check(s.prompt(tokens) == 220, "checkpoint did not move to image boundary");
    }
    {
        Session s(1, 0);
        std::vector<int32_t> tokens(600, 22);
        s.prompt(tokens);
        check(s.store.count() == 1 && s.prompt(tokens) == 599, "one-buffer cache lost prompt end");
    }
}

int main() {
#ifdef G9_SHIM_COUNTS
    test_pool();
    test_keep_pinned();
#endif
    test_all();
    g_background = true;
    test_all();
    test_background_copy();
    std::puts("PASS checkpoint restore and cold-state parity, sys checkpoint, chat resume archive, background copy");
    return 0;
}
