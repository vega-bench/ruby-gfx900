#pragma once
// How many of the DFlash2 drafter's 7 drafts to verify: the count w with the most expected tokens a ms,
// (1 + sum of the running products of its confidences) / (draft + verify of w + 1 columns). The confidences are scaled by
// what the verify accepted so far, the times follow the measured ones (seeded with one MI50's on UD-Q4_K_XL). It only
// picks drafts: the output does not depend on it. G9_DFLASH_W=n: always n.
#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace g9 {

// Verify widths under load (pick_for_load; G9_DFL_LOAD_SCALE, default 1; 0: as with one slot). A pass costs a fixed time
// (every layer's launches and weight reads) and a time a column. Alone, a reply pays the fixed part whatever its width, so a
// doubtful draft costs its column only. In a pass that S slots share, each of them pays a part of it: 1 / S, or what its
// columns take of a full pass (cap columns) when that is more. The expected tokens a ms are higher then, a further column has
// to earn more, and the tail of a doubtful block goes first; drafts that nearly all hold stay. For any confidences the
// width never grows with S. For slots verified in one pass; replies that take turns with a pass each are pick()'s case.
// A shared pass's time is not one slot's: do not give it to time() / observe().
inline bool dfl_load_scale() { const char * v = getenv("G9_DFL_LOAD_SCALE"); return !v || atoi(v) != 0; }
inline float dfl_pass_share(int cols, int slots, int cap) {
    return std::min(1.0f, std::max(1.0f / (float) std::max(1, slots), (float) cols / (float) cap));
}

struct DflCtl {
    static constexpr int P = 7;
    int fixed = getenv("G9_DFLASH_W") ? std::max(1, std::min(P, atoi(getenv("G9_DFLASH_W")))) : 0;
    float tv[P + 2] = {0, 7.7f, 10.0f, 11.8f, 13.6f, 15.3f, 17.3f, 19.6f, 21.9f};   // verify of n columns, ms
    float td = 2.6f;                       // the draft pass, ms
    float cal = 1.0f, sc = 8.0f, sa = 8.0f;   // confidence scale: accepted / expected over the last ~100 tried drafts
    long n_cyc = 0, n_dr = 0, n_acc = 0, hist[P + 1] = {}, tried[P] = {}, ok[P] = {};
    double cs[P] = {};
    float rate = 0;                        // the expected tokens a ms of the last pick
    bool load = dfl_load_scale();
    int pick(const float * conf) {
        if (fixed) return fixed;
        float p = 1.0f, e = 1.0f; int w = 1; rate = 0;
        for (int k = 1; k <= P; ++k) {
            p *= std::min(1.0f, conf[k - 1] * cal); e += p;
            if (const float r = e / (td + tv[k + 1]); r > rate) { rate = r; w = k; }
        }
        return w;
    }
    float pass_ms() const {   // the fixed part of a verify: the line through the times of 1 and P + 1 columns, at 0
        return std::max(0.0f, std::min(tv[1] - (tv[P + 1] - tv[1]) / P, *std::min_element(tv + 1, tv + P + 2)));
    }
    // pick() of the first n_avail drafts (0: none), for a pass that active_slots slots share (and one draft pass: dfl_draft
    // takes several). Every draft and one slot: pick()
    int pick_for_load(const float * conf, int n_avail, int active_slots) {
        n_avail = std::max(0, std::min(n_avail, P));
        if (n_avail == 0) { rate = 0; return 0; }
        if (fixed) return std::min(fixed, n_avail);
        const int S = load ? std::max(1, active_slots) : 1;
        if (S == 1 && n_avail == P) return pick(conf);
        const float base = pass_ms();
        float p = 1.0f, e = 1.0f; int w = 1; rate = 0;
        for (int k = 1; k <= n_avail; ++k) {
            p *= std::min(1.0f, conf[k - 1] * cal); e += p;
            const float ms = td / S + tv[k + 1] - base * (1 - dfl_pass_share(k + 1, S, P + 1));
            if (const float r = e / ms; r > rate) { rate = r; w = k; }
        }
        return w;
    }
    void seen(const float * conf, int w, int a) {
        ++n_cyc; n_dr += w; n_acc += a; ++hist[a];
        for (int k = 0; k < w && k <= a; ++k) {   // drafts whose predecessors all held
            const bool good = k < a;
            ++tried[k]; ok[k] += good; cs[k] += conf[k];
            sc += (conf[k] - sc * 0.01f); sa += ((good ? 1.0f : 0.0f) - sa * 0.01f);
        }
        cal = std::max(0.5f, std::min(1.5f, sa / std::max(1.0f, sc)));
    }
    void time(int cols, float draft_ms, float verify_ms) {
        if (draft_ms > 0) td += (draft_ms - td) * 0.05f;
        if (cols >= 1 && cols <= P + 1 && verify_ms > 0 && verify_ms < 4 * tv[cols]) tv[cols] += (verify_ms - tv[cols]) * 0.05f;
    }
};

// The same choice for Muse Glimmer's DFlash-2 (up to 15 drafts a block, dflash2.h), over a few counts only: 3, 5, 7, 11 or 15
// drafts, verify passes of 4, 6, 8, 12 or 16 columns. Those are even (k_gl_w4 rounds an odd count up anyway) and few, so
// each keeps its captured decode graph. Seeded with two MI25s' times (G9_TSPLIT=0,1, UD-Q4_K_XL): a pass of 8 columns costs 2.7 ms
// more than one of 4, one of 16 costs 21 ms more, so 15 drafts only pay while nearly all of them hold (edits, tool calls).
// The times follow the measured ones: one factor for all counts (another card, quant or context depth moves them together)
// and one a count. It only picks drafts: the output does not depend on it. G9_GL_DFL_ADAPT=0: every draft there is.
struct GlDflCtl {
    static constexpr int P = 15, NW = 5;
    static constexpr int W[NW] = {3, 5, 7, 11, 15};                          // drafts; the verify has one column more
    static constexpr float V0[NW] = {30.7f, 31.0f, 33.4f, 43.5f, 52.1f};     // that verify, ms
    bool on = !getenv("G9_GL_DFL_ADAPT") || atoi(getenv("G9_GL_DFL_ADAPT")) != 0;
    float td = 7.9f;                          // the draft, ms
    float all = 1.0f, one[NW] = {1, 1, 1, 1, 1};   // measured / V0: of every count, of this one besides
    float cal = 1.0f, sc = 8.0f, sa = 8.0f;   // confidence scale, as DflCtl's
    long n_t[NW] = {}, picked[NW] = {};       // passes timed; a reply's passes by count
    float rate = 0;                           // the expected tokens a ms of the last pick
    bool load = dfl_load_scale();
    void begin() { std::fill(picked, picked + NW, 0L); }   // a new reply: what was learned stays
    float tv(int i) const { return V0[i] * all * one[i]; }
    static int index(int n) { for (int i = 0; i < NW; ++i) if (W[i] == n) return i; return -1; }
    // how many of the n_avail drafts with these confidences to verify: the best of W, or all n_avail when that is 3 or fewer
    int pick(const float * conf, int n_avail) {
        n_avail = std::max(0, std::min(n_avail, P));
        rate = 0;
        if (!on || n_avail <= W[0]) return n_avail;
        float p = 1.0f, e = 1.0f; int w = W[0];
        for (int k = 1, i = 0; k <= n_avail; ++k) {
            p *= std::min(1.0f, conf[k - 1] * cal); e += p;
            if (k != W[i]) continue;
            if (const float r = e / (td + tv(i)); r > rate) { rate = r; w = k; }
            ++i;
        }
        return w;
    }
    // pick() for a pass that active_slots slots share (each has had a draft pass of its own). One slot: pick(). Else pick()'s
    // count or a lower one of W, or a single draft, by the line through the times of the narrowest and the widest pass: alone, 4
    // columns cost hardly less than 6 (so 3 is pick()'s least), but two slots' 8 columns cost much less than their 12
    int pick_for_load(const float * conf, int n_avail, int active_slots) {
        const int most = pick(conf, n_avail);
        if (!on || !load || active_slots <= 1 || most == 0) return most;
        const float col = std::max(0.0f, (tv(NW - 1) - tv(0)) / (float) (W[NW - 1] - W[0]));   // ms a column
        const float base = std::max(0.0f, tv(0) - (float) (W[0] + 1) * col);                    // ms a pass
        float p = 1.0f, e = 1.0f; int w = 1;
        rate = 0;
        for (int k = 1; k <= most; ++k) {
            p *= std::min(1.0f, conf[k - 1] * cal); e += p;
            if (k != 1 && k != most && index(k) < 0) continue;
            const float ms = td + base * dfl_pass_share(k + 1, active_slots, P + 1) + col * (float) (k + 1);
            if (const float r = e / ms; r > rate) { rate = r; w = k; }
        }
        return w;
    }
    // after a cycle: its draft and verify times, the n drafts verified, the a of them that held, their confidences
    void observe(float draft_ms, float verify_ms, int n, int a, const float * conf) {
        for (int k = 0; k < n && k <= a; ++k) {   // drafts whose predecessors all held
            sc += conf[k] - sc * 0.01f; sa += (k < a ? 1.0f : 0.0f) - sa * 0.01f;
        }
        cal = std::max(0.5f, std::min(1.5f, sa / std::max(1.0f, sc)));
        if (draft_ms > 0) td += (std::min(draft_ms, 4 * td) - td) * 0.05f;
        const int i = index(n);
        if (i < 0) return;
        ++picked[i];
        if (verify_ms <= 0 || n_t[i]++ < 2) return;   // the first two passes of a width also build its graph
        const float r = std::max(0.75f, std::min(1.25f, verify_ms / tv(i))) - 1;   // one stalled pass moves a time by 2.5 % at most
        all *= 1 + 0.05f * r; one[i] *= 1 + 0.05f * r;
    }
};

// MTP head or DFlash2, per cycle of one reply: the one that made more tokens a ms lately. Starts with a few cycles of each, then
// tries the other for PN cycles now and then (less often while that does not pay, at once when the current one slows down).
// Both draft for the same verify, so the text does not depend on it. G9_DFLASH_SWITCH=0: DFlash2 only.
struct DraftSwitch {
    static constexpr int PN = 6, FIRST = 12, GAP0 = 48, GAPM = 384;   // a trial; the MTP head's first stretch; cycles between trials
    bool on = !getenv("G9_DFLASH_SWITCH") || atoi(getenv("G9_DFLASH_SWITCH")) != 0;
    int cur = 0, best = 0, left = FIRST, gap = GAP0;   // cur: 0 the MTP head, 1 DFlash2; left: cycles until the next decision
    bool fresh = true, probing = true;
    double tok[2] = {}, ms[2] = {}, r0 = 0;
    long n[2] = {}, n_sw = 0;
    double rate(int m) const { return ms[m] > 0 ? tok[m] / ms[m] : 0; }
    bool dflash() const { return !on || cur == 1; }
    void go(int m) { if (m != cur) { cur = m; fresh = true; ++n_sw; } }
    void seen(int tokens, double t) {
        ++n[cur];
        if (!on) return;
        if (!fresh || n[cur] == 1) {   // the first cycle after a switch also pays for the catch-up
            const double k = cur == best ? 0.96 : 1.0;   // a trial counts whole, the one in use over its last ~25 cycles
            tok[cur] = tok[cur] * k + tokens; ms[cur] = ms[cur] * k + t;
        }
        fresh = false;
        --left;
        if (probing) {
            if (left > 0) return;
            if (ms[cur ^ 1] == 0) { go(cur ^ 1); left = PN; return; }
            const int b = rate(best ^ 1) > 1.05 * rate(best) ? best ^ 1 : best;   // a few cycles are noisy: a clear lead only
            gap = b != best ? GAP0 : std::min(gap * 2, GAPM);
            best = b; probing = false; r0 = rate(b); left = gap; go(b);
        } else if (left <= 0 || (left <= gap - 8 && rate(cur) < 0.75 * r0)) { probing = true; left = PN; go(cur ^ 1); tok[cur] = ms[cur] = 0; }
    }
};

} // namespace g9
