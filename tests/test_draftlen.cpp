// CPU-only unit tests for GlDraftLen, GlDraftWorth, and GlDflCtl (src/core/dfl_ctl.h, PR #139).
#include "dfl_ctl.h"
#include <cstdio>

static int g_fail = 0;
static void check(bool ok, const char * msg) {
    if (!ok) { fprintf(stderr, "FAIL: %s\n", msg); ++g_fail; }
}

int main() {
    {
        g9::GlDraftWorth w;
        check(w.draft(), "drafting starts on");
        for (int i = 0; i < 7; ++i) w.seen(0.1, 0.5);
        check(w.draft(), "seven bad drafts are too few to tell");
        w.seen(0.1, 0.5);
        const auto rest = [&] { int off = 0; while (!w.draft()) ++off; return off; };
        check(rest() == 2, "eight bad drafts: two plain passes");
        w.seen(0.1, 0.5);
        check(rest() == 4, "then four");
        w.seen(0.1, 0.5);
        check(rest() == 4, "never more than four solo");
        for (int i = 0; i < 8; ++i) w.seen(3.0, 0.5);
        check(rest() == 0 && rest() == 0, "drafts that pay: on again");
        w.reset();
        int rests = 0;
        for (int i = 0; i < 200; ++i) { w.seen(i % 4 == 3 ? 2.0 : -0.1, 0.4); rests += rest(); }
        check(rests == 0, "prose: three zero drafts + one good never rests");
        w.reset();
        for (int i = 0; i < 200; ++i) w.seen(0.35, 0.4);
        check(rest() == 0, "slightly below cost: keeps drafting");
        w.reset();
        for (int i = 0; i < 3; ++i) w.seen(0.35, 0.4, false);
        check(rest() == 2, "multi-slot: three below cost rests");
        for (int i = 0; i < 6; ++i) { w.seen(0.35, 0.4, false); rests = rest(); }
        check(rests == 16, "multi-slot: up to 16 passes");
    }
    {
        g9::GlDraftLen l;
        check(l.next() == 5, "starts at short block 5");
        l.seen(l.next(), l.next());
        check(l.next() == 15, "full 5/5 block jumps to 15");
        for (int i = 0; i < 40; ++i) l.seen(l.next(), 1);
        check(l.next() == 5, "accepting 1 settles at 5");
        l.seen(l.next(), l.next());
        check(l.next() == 15, "full short block jumps back to 15");
        for (int i = 0; i < 40; ++i) l.seen(l.next(), 2);
        check(l.next() == 7, "accepting 2 settles at 7");
        for (int i = 0; i < 40; ++i) l.seen(l.next(), 3);
        check(l.next() == 11, "accepting 3 snaps 9 -> 11 (in GlDflCtl::W)");
        for (int i = 0; i < 40; ++i) l.seen(l.next(), 0);
        check(l.next() == 3, "nothing accepted settles at 3");
        for (int t = 0; t <= 15; ++t) {
            l.seen(15, t);
            const int n = l.next();
            check(g9::GlDflCtl::index(n) >= 0, "always in GlDflCtl::W");
        }
        l.reset();
        check(l.next() == 5, "reset returns to 5");
    }
    {
        g9::GlDflCtl ctl;
        ctl.on = true;
        float ones[15];
        for (int i = 0; i < 15; ++i) ones[i] = 1.0f;
        for (int i = 0; i < g9::GlDflCtl::NW; ++i) {
            const int w = g9::GlDflCtl::W[i];
            check(ctl.pick(ones, w) == w, "high confidence picks full snapped width");
        }
    }
    printf(g_fail ? "FAILED: %d\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
