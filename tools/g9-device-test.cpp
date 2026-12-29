// tools/g9-device-test.cpp: the device eligibility rule, the record's failure paths, and the device-scope restore path -
// including a restore that fails, which healthy hardware cannot produce, driven through the injected hooks on the real
// entry points so "restored before the answer was assembled" is a tested property, not a reading of the source.
#include "device.h"
#include <cstdio>
#include <string>

static int ran = 0, bad = 0;

static void check(const char * name, bool got, bool want, const std::string & detail = "") {
    ++ran;
    if (got == want) printf("  ok   %-56s %s\n", name, detail.empty() ? "" : detail.c_str());
    else { ++bad; printf("  FAIL %-56s got %s, want %s: %s\n", name, got ? "true" : "false", want ? "true" : "false", detail.c_str()); }
}

// a switch that succeeds and a restore that does not; the calls in between still run on the caller's real device,
// which is enough to measure a rate and read free memory.
static g9::HipHooks fail_restore(int & current, int target) {
    g9::HipHooks h;
    h.get = [&current](int * out) { *out = current; return hipSuccess; };
    h.set = [&current, target](int d) {
        if (d != target) return hipErrorUnknown;
        current = d;
        return hipSuccess;
    };
    return h;
}

int main() {
    std::string why;
    check("built target with 64-lane wavefronts is compatible", g9::device_kernel_compatible(G9_KERNEL_TARGET, 64, why), true);
    why.clear();
    check("gfx908 is refused by this build's kernels", g9::device_kernel_compatible("gfx908", 64, why), false, why);
    why.clear();
    check("gfx90a is refused", g9::device_kernel_compatible("gfx90a", 64, why), false, why);
    why.clear();
    check("32-lane wavefronts are refused", g9::device_kernel_compatible(G9_KERNEL_TARGET, 32, why), false, why);
    why.clear();
    check("an unstated wavefront width is refused", g9::device_kernel_compatible(G9_KERNEL_TARGET, 0, why), false, why);
    why.clear();
    check("an empty arch name is refused", g9::device_kernel_compatible("", 64, why), false, why);

    const g9::DeviceCaps big = g9::device_caps(99999);
    check("an out-of-range index is rejected, not mapped to device 0", !big.found() && !big.error.empty(), true, big.error);
    why.clear();
    check("the upload guard fails on an out-of-range index", !g9::kernels_match_device(99999, why), true, why);
    const g9::DeviceCaps neg = g9::device_caps(-7);
    check("a negative index is rejected", !neg.found(), true, neg.error);
    const g9::CopyProbe pneg = g9::device_measure_copy(-7, 1);
    check("the copy probe rejects an index below -1", pneg.gibs_per_s == 0 && !pneg.error.empty(), true, pneg.error);
    const g9::MemBytes mneg = g9::device_memory(-7);
    check("a memory query rejects an index below -1", mneg.free_b == 0 && !mneg.error.empty(), true, mneg.error);
    const g9::CopyProbe p = g9::device_measure_copy(99999, 1);
    check("the copy probe refuses an out-of-range index", p.gibs_per_s == 0 && !p.error.empty(), true, p.error);

    // the real driver: switch, restore, and the caller's device back before the answer is returned
    int before = -1;
    if (hipGetDevice(&before) != hipSuccess) before = -1;
    const int other = before == 0 ? 1 : 0;
    const int n = g9::device_visible_count();
    if (n > 1) {
        {
            g9::DeviceScope sc(other, "switch test");
            int inside = -1;
            (void) hipGetDevice(&inside);
            check("the scope selects the named device", sc.ok && inside == other, true,
                  "asked " + std::to_string(other) + ", calls run on " + std::to_string(inside));
            sc.restore();
            int back = -1;
            (void) hipGetDevice(&back);
            check("an explicit restore puts the caller's device back", sc.restore_error.empty() && back == before, true,
                  "restored to " + std::to_string(back));
        }
        const g9::MemBytes m1 = g9::device_memory(other);
        check("a memory query on the other card succeeds", m1.free_b > 0 && m1.total_b >= m1.free_b && m1.error.empty(), true,
              std::to_string(m1.free_b / 1048576) + " MiB free on device " + std::to_string(other));

        const g9::CopyProbe pr = g9::device_measure_copy(other, 256);
        int after = -1;
        (void) hipGetDevice(&after);
        check("the copy probe restores this thread before returning",
              pr.gibs_per_s > 0 && pr.prev == before && pr.dev == other && pr.restore_error.empty() && after == before, true,
              std::to_string(pr.gibs_per_s) + " GiB/s on device " + std::to_string(pr.dev) + ", thread back on " + std::to_string(after));
    } else {
        printf("  skip switching tests: only %d device(s) visible\n", n);
    }

    // a restore that fails, on the production entry points: the answer must still say so. Each call gets its own fake
    // state, otherwise a previous switch leaves the fake already on the target and there is no restore left to fail.
    {
        int cur = 0;
        const g9::HipHooks h = fail_restore(cur, 1);
        g9::DeviceScope sc(1, "injected", &h);
        check("the injected scope selects its device", sc.ok && sc.dev == 1 && sc.prev == 0, true, sc.error);
        sc.restore();
        check("a failed restore is reported", !sc.restore_error.empty(), true, sc.restore_error);
        const g9::CopyProbe fp2 = g9::make_probe_result(sc, 358.0, "");
        check("a measured rate and a lost device are both kept",
              fp2.gibs_per_s == 358.0 && !fp2.restore_error.empty() && fp2.error.empty(), true, fp2.restore_error);
        const g9::MemBytes fm = g9::make_memory_result(sc, "hipErrorOutOfMemory reading free memory of device 1", 123, 456);
        check("a query failure and a restore failure are kept apart and both reported",
              !fm.error.empty() && fm.error.find("OutOfMemory") != std::string::npos &&
              fm.error.find("restoring device 0") != std::string::npos && fm.free_b == 0 && fm.total_b == 0, true, fm.error);
    }
    {
        int cur = 0;
        const g9::HipHooks h = fail_restore(cur, 1);
        const g9::CopyProbe pr = g9::device_measure_copy(1, 4, &h);
        check("the copy probe reports a failed restore with its rate",
              pr.gibs_per_s > 0 && !pr.restore_error.empty() && pr.error.empty(), true,
              std::to_string(pr.gibs_per_s) + " GiB/s, " + pr.restore_error);
    }
    {
        int cur = 0;
        const g9::HipHooks h = fail_restore(cur, 1);
        const g9::MemBytes m = g9::device_memory(1, &h);
        check("a memory query reports a failed restore and withholds the numbers",
              !m.error.empty() && m.error.find("restoring device 0") != std::string::npos && m.free_b == 0, true, m.error);
    }
    {   // the same entry points with a fake that can restore: no failure may be reported, and the thread is put back
        int cur = 0;
        g9::HipHooks h;
        h.get = [&cur](int * o) { *o = cur; return hipSuccess; };
        h.set = [&cur](int d) { cur = d; return hipSuccess; };
        const g9::CopyProbe pr = g9::device_measure_copy(1, 4, &h);
        check("a clean switch through the same seam reports no restore failure",
              pr.gibs_per_s > 0 && pr.restore_error.empty() && pr.error.empty() && cur == 0, true,
              std::to_string(pr.gibs_per_s) + " GiB/s, fake thread on " + std::to_string(cur));
    }
    {   // the destructor is only a fallback, but it must still put the caller's device back when restore() was forgotten
        int cur = 0;
        g9::HipHooks h;                        // an honest fake: every call succeeds and records where the thread is
        h.get = [&cur](int * o) { *o = cur; return hipSuccess; };
        h.set = [&cur](int d) { cur = d; return hipSuccess; };
        {
            g9::DeviceScope sc(1, "fallback", &h);
            check("the fallback scope switched", sc.ok && cur == 1, true, "on " + std::to_string(cur));
        }
        check("the destructor fallback restores the caller's device", cur == 0, true, "back on " + std::to_string(cur));
    }

    for (int d = 0; d < n; ++d) {
        const g9::DeviceCaps c = g9::device_caps(d);
        why.clear();
        const bool guard = g9::kernels_match_device(d, why);
        char nm[64];
        snprintf(nm, sizeof nm, "device %d has a record and passes the guard", d);
        check(nm, c.found() && guard, true, c.found() ? (c.bdf + " " + c.target) : c.error);
    }
    printf("== device-test: %d/%d checks as expected\n", ran - bad, ran);
    return bad ? 1 : 0;
}
