// tools/g9-share.h on the CPU (no GPU, no model): who may take a prompt prefix from another slot's cache
// (G9_GL_PREFIX_SHARE) and which slot gives it.
//
//   test_share
#include "g9-share.h"
#include <cstdio>
#include <functional>

using namespace g9share;
static int g_fail = 0;
static void check(bool ok, const std::string & what) { printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str()); fflush(stdout); g_fail += !ok; }

static std::vector<int32_t> seq(int from, int n) { std::vector<int32_t> v((size_t) n); for (int i = 0; i < n; ++i) v[(size_t) i] = from + i; return v; }
static std::vector<int32_t> cat(std::vector<int32_t> a, const std::vector<int32_t> & b) { a.insert(a.end(), b.begin(), b.end()); return a; }

// slots as the engine shows them: tokens, owner, the rings' reach, checkpoint lengths; asked counts the looks at a slot's checkpoints
struct Bed {
    std::vector<std::vector<int32_t>> cur;
    std::vector<std::string> owner;
    std::vector<size_t> min_rw;
    std::vector<std::vector<size_t>> ck;
    std::vector<bool> ok;
    std::vector<int> asked;
    void add(const std::vector<int32_t> & c, const std::string & o, size_t rw = 0, std::vector<size_t> k = {}, bool good = true) {
        cur.push_back(c); owner.push_back(o); min_rw.push_back(rw); ck.push_back(std::move(k)); ok.push_back(good); asked.push_back(0);
    }
    Pick pick(Mode m, const std::string & key, const std::vector<int32_t> & T, int self, size_t have, size_t min_gain) {
        std::vector<DonorView> v(cur.size());
        for (size_t s = 0; s < cur.size(); ++s) { v[s].ok = ok[s]; v[s].owner = &owner[s]; v[s].cur = &cur[s]; v[s].min_rewind = min_rw[s]; }
        return pick_donor(m, key, T, self, have, min_gain, v, [&](int s, size_t c, size_t above) {
            ++asked[(size_t) s];
            size_t best = 0;
            for (size_t k : ck[(size_t) s]) if (k > above && k <= c && k > best) best = k;
            return best;
        });
    }
};

int main() {
    const std::vector<int32_t> sys = seq(1000, 2000);              // a system prompt of 2000 tokens
    const std::vector<int32_t> T = cat(sys, seq(50000, 300));      // a new chat behind it

    printf("the switch\n");
    {
        bool known = false;
        check(parse_mode(nullptr, &known) == Mode::off && known, "unset: off");
        check(parse_mode("", &known) == Mode::off && known, "empty: off");
        check(parse_mode("0", &known) == Mode::off && known, "0: off");
        check(parse_mode("session", &known) == Mode::session && known, "session");
        check(parse_mode("all", &known) == Mode::all && known, "all");
        check(parse_mode("1", &known) == Mode::off && !known, "1 is not a mode: off, and reported");
        check(parse_mode("ALL", &known) == Mode::off && !known, "a misspelt all: off, and reported");
        check(parse_mode("sessions", &known) == Mode::off && !known, "a misspelt session: off, and reported");
    }

    printf("who may take from whom\n");
    {
        check(!may_take(Mode::off, "a", "a"), "off: nobody, not even the same session");
        check(may_take(Mode::session, "a", "a"), "session: the same key");
        check(!may_take(Mode::session, "a", "b"), "session: not another key");
        check(!may_take(Mode::session, "a", "A"), "session: keys are compared as they came");
        check(!may_take(Mode::session, "", ""), "session: two requests without a key are not one session");
        check(!may_take(Mode::session, "", "a") && !may_take(Mode::session, "a", ""), "session: no key takes from nobody, gives to nobody");
        check(may_take(Mode::all, "a", "b") && may_take(Mode::all, "", "") && may_take(Mode::all, "", "b"), "all: everybody");
    }

    printf("the slot a prefix comes from\n");
    {   // the same session, another slot holds the system prompt and its own chat
        Bed b;
        b.add({}, "a");
        b.add(cat(sys, seq(70000, 500)), "a");
        const Pick p = b.pick(Mode::session, "a", T, 0, 0, 512);
        check(p.slot == 1 && p.n == 2000 && p.live, "same session: the whole shared prefix, from the slot's live state");
        check(b.pick(Mode::off, "a", T, 0, 0, 512).slot < 0, "off: nothing");
        check(b.pick(Mode::session, "b", T, 0, 0, 512).slot < 0, "another session: nothing");
        check(b.pick(Mode::session, "", T, 0, 0, 512).slot < 0, "no key: nothing");
        check(b.pick(Mode::all, "", T, 0, 0, 512).slot == 1, "all: taken without a key");
        check(b.pick(Mode::session, "a", T, 1, 0, 512).slot < 0, "never from the request's own slot");
    }
    {   // a slot without a key is nobody's
        Bed b;
        b.add({}, "");
        b.add(cat(sys, seq(70000, 500)), "");
        check(b.pick(Mode::session, "", T, 0, 0, 512).slot < 0, "session: a keyless slot gives nothing to a keyless request");
        check(b.pick(Mode::session, "a", T, 0, 0, 512).slot < 0, "session: nor to a request with a key");
    }
    {   // another session's slot is not looked at: a longer match there changes nothing, its checkpoints are not asked about
        Bed b;
        b.add({}, "a");
        b.add(cat(sys, seq(50000, 200)), "b", 2150, {2000});   // shares 2200 tokens with T, another session
        b.add(cat(sys, seq(70000, 100)), "a");                 // shares 2000, the request's session
        const Pick p = b.pick(Mode::session, "a", T, 0, 0, 512);
        check(p.slot == 2 && p.n == 2000, "the request's own session's slot, not the longer match of another session");
        check(b.asked[1] == 0, "the other session's checkpoints were not asked about");
        Bed c;                                                  // the same without the foreign slot: the same answer
        c.add({}, "a");
        c.add({}, "b");
        c.add(cat(sys, seq(70000, 100)), "a");
        const Pick q = c.pick(Mode::session, "a", T, 0, 0, 512);
        check(q.slot == p.slot && q.n == p.n && q.live == p.live, "the pick is the same whatever the other session's slot holds");
        const Pick r = b.pick(Mode::all, "a", T, 0, 0, 512);
        check(r.slot == 1 && r.n == 2200 && r.live, "all: the longer match wins");
    }
    {   // a slot whose session changed: its tokens are the new owner's
        Bed b;
        b.add({}, "a");
        b.add(cat(sys, seq(70000, 500)), "a");
        b.owner[1] = "b";                                       // a request of b took the slot (and cut it back to its own prompt)
        check(b.pick(Mode::session, "a", T, 0, 0, 512).slot < 0, "a slot another session took gives a nothing any more");
        check(b.pick(Mode::session, "b", T, 1, 0, 512).slot < 0, "and b takes nothing from the slots of a");
    }
    {   // the gain must be worth a copy
        Bed b;
        b.add({}, "a");
        b.add(cat(sys, seq(70000, 500)), "a");
        check(b.pick(Mode::session, "a", T, 0, 1489, 512).slot < 0, "511 tokens more than the slot has: no copy");
        check(b.pick(Mode::session, "a", T, 0, 1488, 512).slot == 1, "512 more: a copy");
        check(b.pick(Mode::session, "a", T, 0, 2000, 512).slot < 0, "nothing more than the slot has: no copy");
        check(b.pick(Mode::session, "a", seq(1000, 400), 0, 0, 512).slot < 0, "a prompt shorter than the least gain: no copy");
    }
    {   // the last token is read again, so a prompt that is all in the other slot is taken up to it
        Bed b;
        b.add({}, "a");
        b.add(cat(T, seq(90000, 50)), "a");
        const Pick p = b.pick(Mode::session, "a", T, 0, 0, 512);
        check(p.slot == 1 && p.n == T.size() - 1 && p.live, "the whole prompt but its last token");
    }
    {   // the other slot's rings moved past the shared prefix: its checkpoint there, if it has one
        Bed b;
        b.add({}, "a");
        b.add(cat(sys, seq(70000, 9000)), "a", 6000, {1500, 2000, 11000});
        const Pick p = b.pick(Mode::session, "a", T, 0, 0, 512);
        check(p.slot == 1 && p.n == 2000 && !p.live, "rings past the prefix: the checkpoint at the system prompt's end");
        b.ck[1] = {1500};
        const Pick q = b.pick(Mode::session, "a", T, 0, 0, 512);
        check(q.slot == 1 && q.n == 1500 && !q.live, "else the longest shorter checkpoint");
        check(b.pick(Mode::session, "a", T, 0, 1000, 512).slot < 0, "a checkpoint that gives too little: no copy");
        b.ck[1] = {};
        check(b.pick(Mode::session, "a", T, 0, 0, 512).slot < 0, "no checkpoint: no copy (the prompt is read)");
        b.min_rw[1] = 2000;
        check(b.pick(Mode::session, "a", T, 0, 0, 512).live, "rings that still reach the prefix: the live state");
    }
    {   // the longest of several, live or not; then the lower slot
        Bed b;
        b.add({}, "a");
        b.add(cat(sys, seq(70000, 9000)), "a", 6000, {2000});              // 2000 by checkpoint
        b.add(cat(seq(1000, 1200), seq(80000, 10)), "a");                   // 1200 live
        b.add(cat(sys, seq(50000, 100)), "a");                              // 2100 live
        b.add(cat(sys, seq(50000, 100)), "a");                              // the same
        const Pick p = b.pick(Mode::session, "a", T, 0, 0, 512);
        check(p.slot == 3 && p.n == 2100 && p.live, "the longest prefix wins, the lower slot of two equal ones");
    }
    {   // a slot whose state is not what its tokens say (an error, or no checkpoints) is skipped
        Bed b;
        b.add({}, "a");
        b.add(cat(sys, seq(70000, 500)), "a", 0, {}, false);
        check(b.pick(Mode::session, "a", T, 0, 0, 512).slot < 0, "a slot that is not usable gives nothing");
    }
    {   // images: text up to the first image row only
        std::vector<int32_t> Ti = cat(seq(1000, 800), std::vector<int32_t>(64, -1));
        Ti = cat(Ti, seq(3000, 900));
        check(text_limit(Ti) == 800, "a prompt with an image: the text before its first row");
        check(text_limit(T) == T.size() - 1, "a text prompt: all but the last token");
        check(text_limit({}) == 0 && text_limit({7}) == 0, "an empty or one-token prompt: nothing");
        Bed b;
        b.add({}, "a");
        b.add(Ti, "a");                                                    // the same prompt, image rows included
        const Pick p = b.pick(Mode::session, "a", Ti, 0, 0, 512);
        check(p.slot == 1 && p.n == 800 && p.live, "the copy ends before the image, whatever follows it");
        check(b.pick(Mode::session, "a", Ti, 0, 400, 512).slot < 0, "and is not made when the text before the image gives too little");
    }
    printf(g_fail ? "FAILED: %d\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
