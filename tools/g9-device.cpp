// tools/g9-device.cpp: print the device capability record the engine branches on. With --bandwidth the copy probe runs
// with the named device selected, and the caller's device is restored afterwards; both are printed so a per-card figure
// can be attributed to the card that produced it.
#include "device.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

int main(int argc, char ** argv) {
    int dev = -1;
    bool bw = false;
    size_t mib = 512;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--bandwidth")) bw = true;
        else if (!strcmp(argv[i], "--dev") && i + 1 < argc) dev = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mib") && i + 1 < argc) mib = (size_t) atoi(argv[++i]);
        else { fprintf(stderr, "usage: g9-device [--dev N] [--bandwidth [--mib MiB]]\n"); return 2; }
    }
    const int n = g9::device_visible_count();
    if (n < 0) { fprintf(stderr, "g9-device: the driver did not answer hipGetDeviceCount\n"); return 1; }
    const g9::DeviceCaps c = g9::device_caps(dev);
    if (!c.found()) { fprintf(stderr, "g9-device: %s\n", c.error.c_str()); return 1; }
    int before = -1;
    if (hipGetDevice(&before) != hipSuccess) before = -1;
    printf("device %d of %d visible; this thread was on device %d before the probe\n", c.index, n, before);
    printf("  name %s, bus id %s\n", c.name.c_str(), c.bdf.empty() ? "not reported" : c.bdf.c_str());
    printf("  target %s (arch %s, sramecc %s, xnack %s)\n", c.target.c_str(), c.arch.c_str(),
           c.sramecc_reported ? (c.sramecc ? "on" : "off") : "not reported",
           c.xnack_reported ? (c.xnack ? "on" : "off") : "not reported");
    printf("  lanes %d, lds_group_kib %d, units %d, clock %lld MHz\n", c.lanes, c.lds_group_kib, c.units, c.clock_mhz);
    printf("  memory %.1f GiB total, as the driver reports it\n", c.memory_bytes / 1073741824.0);
    const g9::MemBytes mb = g9::device_memory(c.index);
    if (mb.error.empty()) printf("  free on this card now: %.2f GiB of %.2f GiB\n", mb.free_b / 1073741824.0, mb.total_b / 1073741824.0);
    else printf("  free memory: %s\n", mb.error.c_str());
    if (c.bandwidth_peak_gibs > 0)
        printf("  bandwidth peak %.0f GiB/s (memory clock and bus width as the driver reports them)\n", c.bandwidth_peak_gibs);
    else
        printf("  bandwidth peak: the driver reports no memory clock or bus width\n");
    printf("  read bandwidth measured: not measured here; the read probe is ticket 9 work\n");
    int rc = 0;
    if (bw) {
        const g9::CopyProbe p = g9::device_measure_copy(c.index, mib);
        if (p.error.empty())
            printf("  copy rate on device %d (%s): %.0f GiB/s, %zu MiB copied three times; each byte is read and "
                   "written, so the memory rate is about twice this\n", p.dev, c.bdf.empty() ? "no bus id" : c.bdf.c_str(),
                   p.gibs_per_s, mib);
        else { printf("  copy rate: %s\n", p.error.c_str()); rc = 1; }
        if (!p.restore_error.empty()) { printf("  device restore: %s\n", p.restore_error.c_str()); rc = 1; }
    }
    int after = -1;
    if (hipGetDevice(&after) != hipSuccess) after = -1;
    printf("  this thread is on device %d after the probe (it was on %d before)\n", after, before);
    std::string why;
    const bool ok = g9::kernels_match_device(c.index, why);
    const std::string verdict = ok ? std::string("run on this device") : ("REFUSED: " + why);
    printf("  this build's kernels (%s, %d-lane exchanges): %s\n", G9_KERNEL_TARGET, g9::kG9KernelLanes, verdict.c_str());
    if (!ok) rc = 1;
    printf("%s\n", g9::device_caps_line(c.index).c_str());
    return rc;
}
