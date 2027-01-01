#!/usr/bin/env python3
"""k_gl_softmax_t against k_gl_softmax_tile and a double-precision softmax, on the card.

    python3 tests/gl_softmax_gpu.py [--self-test]    needs hipcc on the PATH (or HIPCC) and one gfx906 card

Both kernels are taken verbatim from glimmer.hip and run on the same fp16 scores, tile after tile: windows, causal ends, rows
without a key, one tile and several. Checked: every probability, the tile weights, the running maximum and sum. The new kernel
may be off by no more than twice the old one's error plus one fp16 step. --self-test shifts the window by one key: must exit 1.
"""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HOST = r'''
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>
@@KERNELS@@
#define OK(x) do { if ((x) != hipSuccess) { fprintf(stderr, "HIP error at line %d\n", __LINE__); exit(3); } } while (0)
static uint16_t f2h(float f) { __half h = __float2half(f); uint16_t u; memcpy(&u, &h, 2); return u; }
static double h2d(uint16_t u) { __half h; memcpy(&h, &u, 2); return (double) __half2float(h); }
template <class T> static T * dev(size_t n) { void * p; OK(hipMalloc(&p, n * sizeof(T) + 4096)); OK(hipMemset(p, 0, n * sizeof(T) + 4096)); return (T *) p; }
static int fails = 0;
struct Err { double p = 0, w = 0; };
static void run(const char * name, int total, int BK, int nt, int p0, int swa, float spread, int seed) {
    const int G = 16, rows = G * nt, klo = swa ? std::max(0, p0 - swa + 1) : 0, khi = p0 + nt;
    if (khi - klo != total) { fprintf(stderr, "bad case %s\n", name); exit(3); }
    std::mt19937 rng(seed); std::normal_distribution<float> nd(0.0f, spread);
    const bool single = total <= BK;
    float2 * ml[2] = {dev<float2>(rows), dev<float2>(rows)}, * tw[2] = {dev<float2>(rows), dev<float2>(rows)};
    std::vector<float2> init((size_t) rows, make_float2(-INFINITY, 0.0f));
    for (int i = 0; i < 2; ++i) OK(hipMemcpy(ml[i], init.data(), rows * 8, hipMemcpyHostToDevice));
    std::vector<double> rm((size_t) rows, -INFINITY), rs((size_t) rows, 0.0);
    Err e[2];
    for (int k0 = klo; k0 < khi; k0 += BK) {
        const int k1 = std::min(khi, k0 + BK), nk = k1 - k0, a = std::max(0, k0 - p0), b = swa ? std::min(nt, k1 + swa - 1 - p0) : nt;
        if (a >= b) continue;
        const int r_lo = G * a, nrows = G * (b - a), ld = (nrows + 64) % 2048 ? nrows + 64 : nrows + 128;
        std::vector<uint16_t> S((size_t) nrows * nk), T((size_t) ld * nk);
        for (int r = 0; r < nrows; ++r) for (int k = 0; k < nk; ++k) { const uint16_t h = f2h(nd(rng)); S[(size_t) r * nk + k] = h; T[(size_t) k * ld + r] = h; }
        uint16_t * s0 = dev<uint16_t>(S.size()), * p = dev<uint16_t>(S.size()), * s1 = dev<uint16_t>(T.size());
        OK(hipMemcpy(s0, S.data(), S.size() * 2, hipMemcpyHostToDevice)); OK(hipMemcpy(s1, T.data(), T.size() * 2, hipMemcpyHostToDevice));
        if (single) {
            k_gl_softmax_tile<true, true><<<nrows, 256>>>(s0, (__half *) p, ml[0], tw[0], nk, k0, p0, r_lo, G, swa);
            k_gl_softmax_t<true><<<(nrows + 127) / 128, 512>>>((uint32_t *) s1, nullptr, nullptr, nk, nrows, ld, k0, p0, r_lo, G, swa);
        } else {
            k_gl_softmax_tile<true, false><<<nrows, 256>>>(s0, (__half *) p, ml[0], tw[0], nk, k0, p0, r_lo, G, swa);
            k_gl_softmax_t<false><<<(nrows + 127) / 128, 512>>>((uint32_t *) s1, ml[1], tw[1], nk, nrows, ld, k0, p0, r_lo, G, swa);
        }
        OK(hipDeviceSynchronize());
        OK(hipMemcpy(S.data(), p, S.size() * 2, hipMemcpyDeviceToHost));
        std::vector<uint16_t> in = T;
        OK(hipMemcpy(T.data(), s1, T.size() * 2, hipMemcpyDeviceToHost));
        std::vector<float2> w[2];
        for (int i = 0; i < 2; ++i) { w[i].resize(rows); OK(hipMemcpy(w[i].data(), tw[i], rows * 8, hipMemcpyDeviceToHost)); }
        for (int r = 0; r < nrows; ++r) {
            const int pos = p0 + (r_lo + r) / G, lo = swa ? std::max(k0, pos - swa + 1) : k0, hi = std::min(k1, pos + 1);
            double m = -INFINITY, sum = 0;
            for (int k = lo; k < hi; ++k) m = std::max(m, h2d(in[(size_t) (k - k0) * ld + r]));
            for (int k = lo; k < hi; ++k) sum += exp(h2d(in[(size_t) (k - k0) * ld + r]) - m);
            for (int k = k0; k < k1; ++k) {
                const double want = k >= lo && k < hi ? exp(h2d(in[(size_t) (k - k0) * ld + r]) - m) / sum : 0.0;
                const uint16_t g[2] = {S[(size_t) r * nk + (k - k0)], T[(size_t) (k - k0) * ld + r]};
                for (int i = 0; i < 2; ++i) {
                    const double x = h2d(g[i]), d = std::isfinite(x) ? fabs(x - want) / std::max(want, 6.2e-5) : 1e9;   // relative, absolute below fp16's normal range
                    e[i].p = std::max(e[i].p, d);
                }
            }
            if (!single) {
                const int R = r_lo + r;
                const double mn = std::max(rm[R], m), o = rm[R] == -INFINITY ? 0.0 : rs[R] * exp(rm[R] - mn), t = m == -INFINITY ? 0.0 : sum * exp(m - mn), n = o + t;
                if (n > 0) { rm[R] = mn; rs[R] = n; }
                for (int i = 0; i < 2; ++i) {
                    const float2 q = w[i][r];
                    if (t == 0.0) { if (i == 1 && q.y != 0.0f) e[i].w = 1e9; continue; }   // a tile without a key must not count
                    e[i].w = std::max(e[i].w, std::max(fabs(q.x - o / n), fabs(q.y - t / n)));
                }
            }
        }
        for (int r = nrows; r < ld; ++r) for (int k = 0; k < nk; ++k)   // the padding is nobody's
            if (T[(size_t) k * ld + r] != in[(size_t) k * ld + r]) { ++fails; fprintf(stderr, "FAIL %s: padding written\n", name); r = ld; break; }
        OK(hipFree(s0)); OK(hipFree(p)); OK(hipFree(s1));
    }
    const bool ok = e[1].p <= 2 * e[0].p + 9.8e-4 && e[1].w <= 2 * e[0].w + 1e-5;
    fails += !ok;
    printf("%s %-28s p: old %.2e new %.2e   tile weights: old %.2e new %.2e\n", ok ? "OK  " : "FAIL", name, e[0].p, e[1].p, e[0].w, e[1].w);
    for (int i = 0; i < 2; ++i) { OK(hipFree(ml[i])); OK(hipFree(tw[i])); }
}
int main() {
    run("one tile, from the start", 512, 1024, 512, 0, 0, 3.0f, 1);
    run("one tile, odd key count", 701, 1024, 100, 601, 0, 3.0f, 2);
    run("causal, 3 tiles", 2600, 1024, 512, 2088, 0, 3.0f, 3);
    run("causal, sharp scores", 2048, 1024, 256, 1792, 0, 25.0f, 4);
    run("causal, flat scores", 2048, 1024, 256, 1792, 0, 0.01f, 5);
    run("window 2048, tiles of 512", 2559, 512, 512, 4000, 2048, 3.0f, 6);
    run("window 2048, tiles of 1024", 2559, 1024, 512, 4000, 2048, 3.0f, 7);
    run("window longer than the text", 900, 512, 300, 600, 2048, 3.0f, 8);
    run("few rows", 1500, 1024, 3, 1497, 0, 3.0f, 9);
    printf("SOFTMAX-FAILS=%d\n", fails);
    return fails != 0;
}
'''


def kernel(src, name):
    at = re.search(r"template <[^>]*>\n__global__ void __launch_bounds__\(\d+\) %s\(" % name, src).start()
    return src[at:src.index("\n}\n", at) + 3]


def main():
    src = (Path(__file__).resolve().parents[1] / "src/models/muse-glimmer/glimmer.hip").read_text()
    exp2 = re.search(r"^static .*gl_exp2\(float x\).*$", src, re.M).group(0)
    new = kernel(src, "k_gl_softmax_t")
    if "--self-test" in sys.argv:
        old = "p - swa + 1 - k0"
        assert old in new
        new = new.replace(old, "p - swa - k0")
    code = HOST.replace("@@KERNELS@@", "\n".join([kernel(src, "k_gl_softmax_tile"), exp2, new]))
    with tempfile.TemporaryDirectory(prefix="gl-softmax-") as tmp:
        (Path(tmp) / "t.hip").write_text(code)
        cmd = [os.environ.get("HIPCC", "hipcc"), "-std=c++20", "-O3", "--offload-arch=gfx906", "-o", tmp + "/t", tmp + "/t.hip"]
        if subprocess.run(cmd).returncode:
            return 2
        return subprocess.run([tmp + "/t"]).returncode


if __name__ == "__main__":
    sys.exit(main())
