// Checkpoints of a sequence's recurrent state, tied to the token prefix they were taken at, for prefix reuse.
// Recurrent state cannot be rolled back, so a regenerate/edit restores the longest saved prefix and re-runs the
// rest. Qwen: GDN + conv state (~157 MB). Inkling: short-conv states + SWA ring buffers. Full-attention KV needs no
// copy (positions past the prefix are simply overwritten). Checkpoints live in VRAM (0.4 ms copy) and spill to
// pinned host RAM (~11 ms) when the VRAM slots are full; least recently used ones go first.
#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>
#include <list>
#include <string>
#include <functional>
#include <utility>
#include <hip/hip_runtime.h>
#include "device.h"

namespace g9 {

// s: the region lives on another card and is copied on that card's stream s (tensor split). A store with such a region
// keeps every checkpoint in host RAM (a VRAM copy across cards would be a peer copy).
struct StateRegion { void * dev; size_t bytes; hipStream_t s = nullptr; };

class CheckpointStore {
public:
    CheckpointStore(std::vector<StateRegion> regions, int n_vram, size_t host_budget);
    ~CheckpointStore();
    size_t bytes_per_checkpoint() const { return per_; }
    // Copies to host RAM in the background from here on: a save sets the state aside on the card (one checkpoint's bytes of VRAM,
    // under 1 ms) and a stream of its own brings it to the host while the caller goes on. False: no room, or regions on two
    // cards; saves wait for the copy as before. Everything that touches the host bytes waits for it first.
    bool background(size_t keep_free);

    // snapshot the regions as the state after `prefix` (all tokens fed so far). `ident`: what else the state depends
    // on beyond the tokens (Inkling: the image spans below the prefix, by full identity); it stays with the bytes
    // through refresh, host spill and eviction. A checkpoint is the same one only if prefix and ident both match.
    // keep: a place other conversations start from; the newest KEEP of these give way last.
    static constexpr int KEEP = 2;
    void save(const std::vector<int32_t> & prefix, hipStream_t s, const std::string & ident = {}, bool before_tail = false, bool keep = false);

    // --edit-checkpoint: feed tokens [from, size - 1) with a second checkpoint before the prompt's editable end, for clients
    // that edit the last message. The caller feeds the last token separately for the next logits. Checkpoints past `from`
    // are dropped first: the KV rows from there on are rewritten, and a snapshot taken over rows fed in other chunks would no
    // longer match them even for the same token ids. Off (the release path), the server feeds [from, size - 1) in one range.
    // sys_cut (--sys-checkpoint, > 0): also a checkpoint at that length, the end of the system prompt and tools, so a new
    // conversation that shares them restores there; keep_cut: as one to keep (save). tail_cut false: no before-tail checkpoint (--edit-checkpoint off).
    // fork_cut (G9_GL_CKPT_FORK, > 0): also a 512-aligned checkpoint at a detected prefix divergence boundary.
    template<class Feed, class Prepare>
    void prefill(const std::vector<int32_t> & tokens, int from, hipStream_t s, Feed feed, Prepare prepare,
                 const std::function<std::string(size_t)> & identity = {}, int sys_cut = 0, bool tail_cut = true,
                 int fork_cut = 0, bool keep_cut = false) {
        discard_from((size_t) from + 1);
        const int end = (int) tokens.size() - 1;
        if (from >= end) return;
        auto snapshot = [&](int n, bool before_tail, bool keep = false) {
            prepare();
            save({tokens.begin(), tokens.begin() + n}, s, identity ? identity(n) : std::string{}, before_tail, keep);
        };
        int cuts[2] = {sys_cut, fork_cut};
        if (cuts[0] > cuts[1]) std::swap(cuts[0], cuts[1]);
        for (int c : cuts) {
            if (c > from && c < end && !(tokens[c - 1] < 0 && tokens[c] < 0)) {
                feed(from, c);
                snapshot(c, false, keep_cut && c == sys_cut);
                from = c;
            }
        }
        // leave 128 .. 255 tokens for a changing suffix on long prompts, the cut aligned so that small edits on successive
        // turns reuse the same checkpoint
        int cut = !tail_cut ? 0 : end < 256 ? end / 2 : (end / 128 - 1) * 128;
        while (cut > from && tokens[cut - 1] < 0 && tokens[cut] < 0) --cut;   // an image is one span of negative ids: not cut
        if (cut > from) {
            feed(from, cut);
            snapshot(cut, true);
            from = cut;
        }
        feed(from, end);
        snapshot(end, false);
    }
    // restore the longest checkpoint with an empty ident whose prefix is a prefix of `tokens` (strictly shorter or
    // equal); returns its length, 0 if none (state untouched then)
    size_t restore_longest(const std::vector<int32_t> & tokens, hipStream_t s);
    // the same among the checkpoints `accept` takes (its prefix and ident)
    size_t restore_longest(const std::vector<int32_t> & tokens, hipStream_t s,
                           const std::function<bool(const std::vector<int32_t> &, const std::string &)> & accept);
    void clear();
    // drop every checkpoint longer than n tokens: the KV rows from n on are about to be rewritten, so none of them can be
    // restored correctly again (audit 12-16, G9_CKPT_DROP_PAST in the server)
    void drop_after(size_t n) { discard_from(n + 1); }
    size_t count() const { return items_.size(); }
    // maximum checkpoints that fit in VRAM + host budget simultaneously
    size_t max_checkpoints() const { return (size_t) n_vram_ + (per_ ? host_budget_ / per_ : 0); }
    // the length restore_longest(tokens, s) would restore, without restoring (0: none)
    size_t longest(const std::vector<int32_t> & tokens) const;
    size_t longest(const std::vector<int32_t> & tokens,
                   const std::function<bool(const std::vector<int32_t> &, const std::string &)> & accept) const;
    // chat resume: every checkpoint with an empty ident whose prefix is a prefix of `tokens`, longer than min_len and at
    // most max_len: f(length, its bytes (bytes_per_checkpoint(), the regions in order), bytes on the host)
    void each_prefix_of(const std::vector<int32_t> & tokens, size_t min_len, size_t max_len,
                        const std::function<void(size_t, const void *, bool)> & f) const;
    // load a checkpoint's bytes (e.g. from another slot's each_prefix_of) into this store's own regions
    void load_bytes(const void * src, bool host, hipStream_t s) { copy_in(src, host ? hipMemcpyHostToDevice : hipMemcpyDeviceToDevice, s); if (host) sync_all(s); }

private:
    struct Item { std::vector<int32_t> prefix; std::string ident; void * vram = nullptr; void * host = nullptr; bool before_tail = false; bool keep = false; };
    void discard_from(size_t first_length);
    void * alloc_host();
    void * take_host(const Item * older_than = nullptr);
    void mark_kept();   // the newest item is one to keep: at most KEEP are
    void say(int what, const char * text);   // a log line, once a store and reason (audit 12-16: these were silent)
    std::vector<void *> free_host_;          // G9_CKPT_KEEP_PINNED: pinned buffers of dropped checkpoints, kept for reuse
    unsigned said_ = 0;
    void copy_out(void * dst, hipMemcpyKind k, hipStream_t s);
    void copy_in(const void * src, hipMemcpyKind k, hipStream_t s);
    void sync_all(hipStream_t s);
    void settle() const;                     // the background copy is done
    void * aside_ = nullptr;                 // background(): the state on its way to the host
    hipStream_t bg_ = nullptr;
    mutable bool moving_ = false;
    std::vector<StateRegion> regions_;
    size_t per_ = 0;
    int n_vram_;
    size_t host_budget_, host_used_ = 0;
    std::vector<void *> free_vram_;
    std::list<Item> items_;   // front = most recently used
};

// Chat resume (G9_CHAT_RESUME_MB): conversations that slots let go, kept in pinned host RAM. A slot holds one sequence;
// when a request leaves the slot's conversation before its end, the rows past the shared prefix are about to be
// rewritten. The slot's checkpoints past that point (normally the end of the conversation's last prompt) are kept here
// with the per-row buffers they need (KV of every attention layer, the indexer cache: Qwen35::seq_regions) for rows
// [0, n). A later request whose prompt extends one of them restores KV rows and recurrent state on any slot instead of
// reading the conversation again. One budget for all slots; the least recently used conversation goes first. Pinned
// memory is taken in chunks when needed and kept for reuse (at most the budget).
class ConvArchive {
public:
    // a recurrent state at length n: CheckpointStore bytes at src (host: in host RAM), or src null: put's `live` regions
    struct Point { size_t n; const void * src; bool host; };
    ConvArchive(size_t budget, size_t state_bytes);
    ~ConvArchive();
    // keep tokens[0, n) with the rows [0, n) of `rows` (n = the longest point) and the points' states; an entry this one
    // extends is dropped. False when it does not fit the budget (nothing kept then).
    bool put(const std::vector<int32_t> & tokens, const std::vector<StateRegion> & rows, const std::vector<Point> & pts, hipStream_t s,
             const std::vector<StateRegion> & live = {});
    // the longest point n <= max_n whose tokens are a prefix of T (0: none); `ref` names it for load
    struct Ref { int entry = -1; int point = -1; };
    size_t find(const std::vector<int32_t> & T, size_t max_n, Ref & ref) const;
    // the point's state into `state` and rows [0, n) into `rows` (seq regions for n, the same order as put's)
    void load(const Ref & ref, const std::vector<StateRegion> & rows, const std::vector<StateRegion> & state, hipStream_t s);
    size_t bytes_used() const { return used_; }
    size_t entries() const { return items_.size(); }

private:
    struct Chunks { std::vector<uint8_t *> c; size_t bytes = 0; };
    struct Entry {
        int id;
        std::vector<int32_t> tokens;
        uint64_t hash;                       // FNV-1a of the first min(tokens, 64) ids: a quick reject
        std::vector<size_t> row_off;         // where each row region starts in `rows`
        Chunks rows;
        std::vector<std::pair<size_t, Chunks>> pts;
    };
    bool take(size_t bytes, Chunks & out);   // chunks for `bytes`, evicting least recently used entries
    void give(Chunks & c);
    void copy(Chunks & c, size_t off, const void * src, size_t bytes, hipMemcpyKind k, hipStream_t s);   // into the chunks
    void copy_back(const Chunks & c, size_t off, void * dst, size_t bytes, hipStream_t s) const;        // out to the device
    size_t budget_, per_, chunk_ = (size_t) 32 << 20, used_ = 0;   // used_: chunks held by entries
    std::vector<uint8_t *> free_;            // pinned chunks kept for reuse
    size_t pinned_ = 0;                      // all pinned chunks (entries + free_)
    std::list<Entry> items_;                 // front = most recently used
    int next_id_ = 0;
};

} // namespace g9
