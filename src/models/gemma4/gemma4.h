#pragma once
#include "ckpt.h"
#include "device.h"
#include "fit.h"
#include <cstdlib>
#include "gemma4_config.h"
#include "suffix_ctl.h"
#include <memory>
#include <string>
#include <vector>

namespace g9 {

// Gemma 4 26B-A4B: one text sequence, f16 KV. The global layers' KV rows are append-only; the sliding layers keep a ring of
// n_swa + spare rows, which is the state a checkpoint copies.
// Drafting (a separate file, arch "gemma4-assistant"): four small layers without a KV cache of their own. They read the cache of the
// model's last sliding and last global layer, and start from its last hidden state and the token picked after it.
class Gemma4 {
    struct Engine;
    Gemma4Config c;
    int capacity, past = 0, hidden = 0;   // hidden: the row of the last pass that holds the newest token's hidden state
    DevBuf rings, kv, work;
    std::unique_ptr<Engine> engine;
    enum { NONE, LAST, ALL };   // logits of a pass
    void forward(const int32_t * tokens, int n, int logits, const float * rows = nullptr);
    void draft_step(int32_t token, int from);
    void reserve_wide();
    void attention_wide(const float * q, const void * k, const void * v, float * out, int nt, int hd, int kv_heads, int ldk, int first, int keys, int window, bool whole = false);
    friend struct Gemma4Fixture;

public:
    static constexpr int chunk = 1024;   // prompt tokens a pass
    static constexpr int narrow = 16;    // up to this many go through the decode kernels, more through the batched ones
    static constexpr int draft_depth = 5;     // drafts a cycle, and the lead a draft needs over the second choice, unless asked otherwise
    static constexpr float draft_gap = 2.0f;
    static constexpr int few = 8;        // tokens a check takes at most (as mv_q8_quad)
    // f must outlive this: the embedding rows are read from it. draft: the drafter's file, or null
    Gemma4(const GGUFFile & f, const Gemma4Config & cfg, int ctx, const GGUFFile * draft = nullptr);
    ~Gemma4();
    void reset() { past = 0; }
    void resume(int n) { past = n; }    // the state regions hold the state after n tokens
    void read(const int32_t * tokens, int n, bool logits);   // at most `chunk` tokens; the last one's logits when asked for
    void prefill(const std::vector<int32_t> & tokens);
    // A picture: n rows of n_embd floats (the projector's, at most `chunk`), one position each, read in one pass. In the sliding layers
    // every row sees the whole picture, in the global ones the rows before it, as llama.cpp reads the 26B's pictures
    void read_rows(const float * rows, int n, bool logits);
    bool takes_rows() const;
    void decode(int32_t token) { read(&token, 1, true); }
    void logits_to_host(float * out, int row = 0);
    // the K (1 .. 64) largest logits of rows [0, rows), sorted, ties to the lower id
    void topk(int rows, int K, int32_t * ids, float * vals);
    // Speculation. draft: up to n tokens after `token`, which was picked but not read yet; it stops after one whose logit leads the
    // second by less than `gap`. Returns how many. check: reads n tokens (at most few) with logits for each. keep: only the first n of them
    // stay read
    bool has_draft() const;
    int draft(int32_t token, int n, float gap, int32_t * out);
    void check(const int32_t * tokens, int n);
    void keep(int n);
    // asked, or the one mtp-*.gguf beside the model that fits it; "": none
    static std::string find_draft(const std::string & model, const Gemma4Config & c, const std::string & asked);
    int n_past() const { return past; }
    int n_vocab() const { return c.n_vocab; }
    int n_embd() const { return c.n_embd; }
    std::vector<StateRegion> state_regions() const { return {{rings.p, rings.n}}; }
    hipStream_t stream() const;
    static int ring_rows(const Gemma4Config & c) { return c.n_swa + 64; }   // the window, and room for the rows a check takes back
    // values between two K (or V) rows of a layer's cache. A global layer's rows are 64 apart from a power of two, which the prompt's matmuls
    // over them would pay for (every row on the same memory channel); a sliding layer's are copied out for that
    static int cache_width(const Gemma4Config & c, int i) { return c.kv_width(i) + (c.is_swa[i] ? 0 : 64); }
    static size_t global_bytes(const Gemma4Config & c);   // of a context token
    static size_t validate(const GGUFFile & f, const Gemma4Config & c);   // every tensor's shape and type; returns the weights' bytes
    static FitPlan fit(const GGUFFile & f, const Gemma4Config & c, bool card = true, const GGUFFile * draft = nullptr);
};

// Where a cycle's drafts come from: the text so far when its end repeats an earlier stretch (a file being edited, a tool result quoted),
// which costs nothing, else the drafter. A lookup needs a longer match after its drafts were turned down, a shorter one after they held.
//
// How far the drafter goes is learnt as the reply is written. A column more in the check costs about a quarter of a decode step, and it
// pays only when every draft before it holds too. held[k]: how often draft k held when the ones before it did (a running mean). The
// chain goes on while the chance that it holds that far is above `worth`; every 12th cycle tries one more, so the means stay alive.
// Prose keeps one or two drafts, code all of them. The reply is the same at any depth.
class Gemma4Drafts {
    SuffixIndex ix;
    int need = 10;
    float held[Gemma4::few] = {0.8f, 0.8f, 0.8f, 0.8f, 0.8f, 0.8f, 0.8f, 0.8f};
    long cycles = 0;
    const float worth = getenv("G9_GEMMA_DRAFT_WORTH") ? (float) atof(getenv("G9_GEMMA_DRAFT_WORTH")) : 0.6f;   // 0: always the whole depth
    int far(int depth) {
        if (worth <= 0) return depth;
        float p = 1;
        int d = 0;
        while (d < depth && (p *= held[d]) >= worth) ++d;
        if (++cycles % 12 == 0) ++d;
        return std::min(d, depth);
    }
public:
    bool from_text = false;   // the last propose()
    int propose(Gemma4 & m, const std::vector<int32_t> & seen, int32_t next, int most, int depth, float gap, int32_t * out) {
        from_text = false;
        if (depth < 1 || most < 1) return 0;
        ix.sync(seen.data(), seen.size());
        const int n = (int) seen.size() + 1;
        auto at = [&](int i) { return i + 1 < n ? seen[i] : next; };
        const auto hit = ix.find(seen.data(), seen.size(), at, n, out, std::min(most, Gemma4::few - 1), need, true, true);
        if (hit.c > 0) { from_text = true; return hit.c; }
        if (!m.has_draft()) return 0;
        const int d = std::min(most, far(depth));
        return d > 0 ? m.draft(next, d, gap, out) : 0;
    }
    void result(int drafted, int kept) {
        if (!from_text) {   // drafts 0 .. kept - 1 held, draft `kept` (if there was one) did not; nothing is known of the ones after it
            for (int k = 0; k < drafted && k <= kept && k < Gemma4::few; ++k) held[k] += ((k < kept ? 1.0f : 0.0f) - held[k]) / 16;
            return;
        }
        if (!drafted) return;
        need = kept == drafted ? std::max(6, need - 1) : kept * 2 < drafted ? std::min(32, need + 4) : need;
    }
};

} // namespace g9
