// CPU unit tests for src/core/coop_grid.h:
//   g++ -std=c++17 -Wall -Wextra -Isrc/core tests/coop_grid.cpp -o /tmp/coop_grid && /tmp/coop_grid
#define COOP_GRID_NO_HOST
#include "coop_grid.h"
#include <cstdio>

static int bad = 0;
#define CHECK(x) do { if (!(x)) { ++bad; printf("FAIL line %d: %s\n", __LINE__, #x); } } while (0)

int main() {
    using namespace g9;
    bool clamped = false;

    // 64-CU MI25: default full 64 blocks, optional reduction via G9_RS_G, clamping above 64
    CHECK(coop_rs_grid(64, 64, 0, &clamped) == 64 && !clamped);
    CHECK(coop_rs_grid(128, 64, 0, &clamped) == 64 && !clamped);
    CHECK(coop_rs_grid(64, 64, 56, &clamped) == 56 && !clamped);
    CHECK(coop_rs_grid(64, 64, 80, &clamped) == 64 && clamped);

    // 56-CU MI25: auto-sizes to 56, clamps G9_RS_G=64 down to 56
    CHECK(coop_rs_grid(56, 64, 0, &clamped) == 56 && !clamped);
    CHECK(coop_rs_grid(56, 64, 64, &clamped) == 56 && clamped);
    CHECK(coop_rs_grid(56, 64, 48, &clamped) == 48 && !clamped);
    CHECK(coop_rs_grid(0, 64, 0, &clamped) == 0 && !clamped);

    // MR = 24 round-count fit across 56-CU, 48-CU, 36-CU, and 32-CU grids
    CHECK(coop_ffn_fits_mr(64, 24, true, 24));
    CHECK(coop_ffn_fits_mr(56, 24, true, 24));
    CHECK(coop_ffn_fits_mr(56, 24, false, 24));
    CHECK(!coop_ffn_fits_mr(56, 24, true, 14));   // old MR = 14 would overflow at G=56, C=24 (16 rounds)
    CHECK(coop_ffn_fits_mr(36, 24, true, 24));    // 24*9*4 = 864 / 36 = 24 rounds
    CHECK(!coop_ffn_fits_mr(32, 24, true, 24));   // 864 / 32 = 27 > 24
    CHECK(coop_ffn_fits_mr(32, 21, true, 24));    // 21*9*4 = 756, ceil(756/32) = 24 <= 24

    // Cooperative mixer plan: 64-CU split_cs uses k_hcx for nt > 8
    {
        auto p = coop_hc_plan(12, true, true, false, true, false, true);
        CHECK(p.ok && p.use_x);
    }
    // 56-CU split_cs (k_hcx cannot fit 64 blocks): falls back to k_hcfn/k_hcw for nt <= 16
    {
        auto p = coop_hc_plan(9, true, false, false, true, true, true);
        CHECK(p.ok && !p.use_x && !p.w[0] && p.w[1]);
    }
    // 56-CU split_cs for nt > 16 without k_hcx: both ranks fall back to unfused (ok == false)
    {
        auto p = coop_hc_plan(17, true, false, false, true, false, true);
        CHECK(!p.ok && !p.use_x);
    }
    // Asymmetric failure (rank 1 lacks 60 resident blocks): both ranks fall back together
    {
        auto p = coop_hc_plan(6, true, false, true, true, false, false);
        CHECK(!p.ok && !p.use_x);
    }
    // Single-card / non-split: uses w0/fn0 regardless of w1/fn1
    {
        auto p = coop_hc_plan(4, false, false, false, true, false, false);
        CHECK(p.ok && !p.use_x && !p.w[0]);
        auto q = coop_hc_plan(4, false, false, false, false, true, true);
        CHECK(!q.ok);
    }

    printf(bad ? "%d checks failed\n" : "coop_grid: all checks passed\n", bad);
    return bad != 0;
}
