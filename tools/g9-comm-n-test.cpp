// g9-comm-n-test: the N-card collectives (src/core/comm_n.h) on the cards that are there; no model file.
//   g9-comm-n-test [--no-bench] [--n N]     (--n: only that many ranks)
// N = 2, 3, 4, 6, 8 ranks: on N cards when there are as many (GPU path, for each G9_RS_P2P mode), else on the cards in turn (0,1,0,1 ..:
// host-sync mode). Every rank's result against the documented order of the sums, bit for bit, and against fp64 within the rounding bound.
// On the GPU path also: recorded graphs replayed 50 times with new inputs each time, and the bench. Then number wrap, a 4-stage
// pipeline, back-pressure of a late reader, and a rank that never comes (must end with an error, not hang).
// Exit 0: some ran and all passed. The last line says which N ran on the GPU path: the others say nothing about it.
#include "comm_n.h"
#include "dgraph.h"
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <thread>

using namespace g9;

static int g_fail = 0, g_pass = 0;
static void verdict(bool ok, const std::string & what) {
    printf("  %-4s %s\n", ok ? "ok" : "FAIL", what.c_str());
    fflush(stdout);
    ++(ok ? g_pass : g_fail);
}

static uint64_t mix(uint64_t z) {   // splitmix64
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
// wide exponents, so that another order of the sums gives other bits; some subnormals and -0
static std::vector<float> rand_f32(int n, uint64_t salt) {
    std::vector<float> v(n);
    for (int i = 0; i < n; ++i) {
        const uint64_t u = mix(salt * 0x100000001ull + i);
        const uint32_t e = u % 97 == 0 ? 0 : 107 + (uint32_t) (u >> 40) % 41, m = u % 193 == 0 ? 0 : (uint32_t) (u >> 8) & 0x7fffff;
        const uint32_t b = (uint32_t) (u >> 63) << 31 | (u % 193 == 0 ? 0 : e) << 23 | m;
        memcpy(&v[i], &b, 4);
    }
    return v;
}
static std::vector<uint16_t> rand_f16(int n, uint64_t salt) {   // any finite half; element 0 the largest, its sum is no fp16
    std::vector<uint16_t> v(n);
    for (int i = 0; i < n; ++i) {
        const uint64_t u = mix(salt * 0x100000001ull + i);
        v[i] = (uint16_t) ((u >> 63) << 15 | ((u >> 20) % 31) << 10 | (u & 1023));
    }
    if (n) v[0] = 0x7bff;
    return v;
}
static float h2f(uint16_t h) {
    const int e = h >> 10 & 31, m = h & 1023;
    const float f = e ? std::ldexp((float) (1024 + m), e - 25) : std::ldexp((float) m, -24);
    return h & 0x8000 ? -f : f;
}

// the documented order (comm_n.h), written here on its own
static float ref_sum(const float * v, int n) {
    switch (n) {
        case 2: return v[0] + v[1];
        case 4: return (v[0] + v[1]) + (v[2] + v[3]);
        case 8: return ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
    }
    float s = v[0];
    for (int r = 1; r < n; ++r) s += v[r];
    return s;
}
struct Ref { std::vector<float> f; std::vector<double> d, mag; };
static Ref reference(const std::vector<std::vector<float>> & in) {
    const int N = (int) in.size(), n = (int) in[0].size();
    Ref r{std::vector<float>(n), std::vector<double>(n), std::vector<double>(n)};
    for (int i = 0; i < n; ++i) {
        float v[G9_MAX_CARDS];
        for (int k = 0; k < N; ++k) { v[k] = in[k][i]; r.d[i] += v[k]; r.mag[i] += std::fabs((double) v[k]); }
        r.f[i] = ref_sum(v, N);
    }
    return r;
}
// "" or what is wrong
static std::string compare(const Ref & ref, const std::vector<std::vector<float>> & out) {
    const int N = (int) out.size(), n = (int) ref.f.size();
    for (int r = 0; r < N; ++r) {
        int bad = 0, first = -1;
        for (int i = 0; i < n; ++i) {
            const bool b = memcmp(&out[r][i], &ref.f[i], 4) != 0 || std::fabs(out[r][i] - ref.d[i]) > N * 0x1p-24 * ref.mag[i];
            if (b && !bad++) first = i;
        }
        char s[160];
        if (bad) {
            snprintf(s, sizeof s, "rank %d: %d of %d differ, first [%d] %a, want %a", r, bad, n, first, out[r][first], ref.f[first]);
            return s;
        }
    }
    return "";
}

constexpr int MAXN = 1 << 20;   // 4 MiB of fp32

struct Rank { hipStream_t st = nullptr; float * x = nullptr, * y = nullptr, * z = nullptr; uint16_t * h = nullptr; int * dseq = nullptr; };
struct Group {
    std::vector<int> devs;
    CommN c;
    std::vector<Rank> r;
    uint32_t seq = 0;   // the last all-reduce
    Group(const std::vector<int> & d, int mode) : devs(d), c(d, MAXN, mode), r(d.size()) {
        for (size_t k = 0; k < r.size(); ++k) {
            G9_CK(hipSetDevice(devs[k]));
            G9_CK(hipStreamCreateWithFlags(&r[k].st, hipStreamNonBlocking));
            G9_CK(hipMalloc((void **) &r[k].x, MAXN * 4));
            G9_CK(hipMalloc((void **) &r[k].y, MAXN * 4));
            G9_CK(hipMalloc((void **) &r[k].z, MAXN * 4));
            G9_CK(hipMalloc((void **) &r[k].h, MAXN * 2));
            G9_CK(hipMalloc((void **) &r[k].dseq, 16));   // [0] the all-reduces, [1] the channel 0 -> 1
        }
    }
    ~Group() {
        for (size_t k = 0; k < r.size(); ++k) { (void) hipSetDevice(devs[k]); (void) hipStreamSynchronize(r[k].st); }
        for (size_t k = 0; k < r.size(); ++k) {
            (void) hipSetDevice(devs[k]);
            for (void * p : {(void *) r[k].x, (void *) r[k].y, (void *) r[k].z, (void *) r[k].h, (void *) r[k].dseq}) (void) hipFree(p);
            (void) hipStreamDestroy(r[k].st);
        }
        (void) hipSetDevice(0);
    }
    int n() const { return (int) r.size(); }
    // f(rank) on a thread a rank, as the engines run
    void each(const std::function<void(int)> & f) {
        std::vector<std::thread> t;
        for (int k = 0; k < n(); ++k) t.emplace_back([&, k] { G9_CK(hipSetDevice(devs[k])); f(k); });
        for (auto & x : t) x.join();
    }
    void sync(int k) { G9_CK(hipStreamSynchronize(r[k].st)); }
};
static void up(void * d, const void * s, size_t b) { G9_CK(hipMemcpy(d, s, b, hipMemcpyHostToDevice)); }
static void down(void * d, const void * s, size_t b) { G9_CK(hipMemcpy(d, s, b, hipMemcpyDeviceToHost)); }

struct Inputs {
    std::vector<std::vector<float>> f, hf;
    std::vector<std::vector<uint16_t>> h;
    Inputs(int N, int n, uint64_t salt) {
        for (int k = 0; k < N; ++k) {
            f.push_back(rand_f32(n, salt * 64 + 2 * k));
            h.push_back(rand_f16(n, salt * 64 + 2 * k + 1));
            hf.emplace_back(n);
            for (int i = 0; i < n; ++i) hf[k][i] = h[k][i] == 0x8000 ? -0.0f : h2f(h[k][i]);
        }
    }
};

static uint64_t g_salt = 1;

// fp32 and fp16 back to back, no sync between: s0 and s1 are their numbers
static std::string reduce_once(Group & g, int n, uint32_t s0, uint32_t s1) {
    const Inputs in(g.n(), n, g_salt++);
    std::vector<std::vector<float>> o32(g.n(), std::vector<float>(n)), o16 = o32;
    g.each([&](int k) {
        Rank & r = g.r[k];
        up(r.x, in.f[k].data(), (size_t) n * 4);
        up(r.h, in.h[k].data(), (size_t) n * 2);
        g.c.allreduce_f32(k, r.st, r.x, n, s0);
        g.c.allreduce_f16(k, r.st, (const __half *) r.h, r.y, n, s1);
        g.sync(k);
        down(o32[k].data(), r.x, (size_t) n * 4);
        down(o16[k].data(), r.y, (size_t) n * 4);
    });
    if (const int e = g.c.check_err()) return "timeout at " + std::to_string(e);
    const std::string a = compare(reference(in.f), o32), b = compare(reference(in.hf), o16);
    return !a.empty() ? "fp32 " + a : !b.empty() ? "fp16 " + b : "";
}

static void test_reduce(Group & g, const std::string & tag) {
    std::string bad;
    const std::vector<int> sizes = {1, 3, 7, 8, 13, 255, 3072, 3079, 16384, 16385, 65536 + 5, 262144, MAXN - 1, MAXN, 5, 3072};
    for (int n : sizes) {
        const std::string e = reduce_once(g, n, g.seq + 1, g.seq + 2);
        g.seq += 2;
        if (!e.empty() && bad.empty()) bad = "n " + std::to_string(n) + ": " + e;
    }
    verdict(bad.empty(), tag + ": all-reduce fp32 and fp16, 1 .. " + std::to_string(MAXN) + " elements, all ranks the reference's bits" +
                             (bad.empty() ? "" : " (" + bad + ")"));
}

// the numbers jump (by less than 2^31, the slot alternating) up to and over 2^32
static void test_wrap(const std::vector<int> & devs, int mode, const std::string & tag) {
    Group g(devs, mode);
    const std::vector<uint32_t> s = {1, 2, 0x70000001u, 0x70000002u, 0xe0000001u, 0xe0000002u, 0xfffffffdu, 0xfffffffeu, 0xffffffffu, 0u, 1u, 2u, 3u, 4u};
    std::string bad;
    for (size_t i = 0; i + 1 < s.size(); i += 2) {
        const std::string e = reduce_once(g, 3079, s[i], s[i + 1]);
        if (!e.empty() && bad.empty()) bad = std::to_string(s[i]) + ": " + e;
    }
    verdict(bad.empty(), tag + ": numbers wrap past 2^32" + (bad.empty() ? "" : " (" + bad + ")"));
}

// a recorded step of two all-reduces and a send 0 -> 1, replayed with new inputs: a frozen number or slot reads the last pass's data
static void test_graph(Group & g, const std::string & tag) {
    constexpr int REPLAYS = 50, n = 3072;
    g.c.open_channel(0, 1);
    std::vector<std::unique_ptr<DGraphs>> dg;
    for (int k = 0; k < g.n(); ++k) dg.emplace_back(new DGraphs);
    std::string bad;
    for (int i = 0; i < REPLAYS; ++i) {
        const Inputs in(g.n(), n, g_salt++);
        std::vector<std::vector<float>> o32(g.n(), std::vector<float>(n)), o16 = o32;
        std::vector<float> got(n);
        g.each([&](int k) {
            Rank & r = g.r[k];
            up(r.x, in.f[k].data(), (size_t) n * 4);
            up(r.h, in.h[k].data(), (size_t) n * 2);
            CommN::set_seq(r.st, r.dseq, g.seq);
            CommN::set_seq(r.st, r.dseq + 1, (uint32_t) i);
            dg[k]->launch(DGraphs::key(1, 0), r.st, [&] {
                g.c.allreduce_f32(k, r.st, r.x, n, 1, r.dseq);
                g.c.allreduce_f16(k, r.st, (const __half *) r.h, r.y, n, 2, r.dseq);
                if (k == 0) g.c.send_f32(0, 1, r.st, r.x, n, 1, r.dseq + 1);
                if (k == 1) g.c.recv_f32(0, 1, r.st, r.z, n, 1, r.dseq + 1);
            });
            g.sync(k);
            down(o32[k].data(), r.x, (size_t) n * 4);
            down(o16[k].data(), r.y, (size_t) n * 4);
            if (k == 1) down(got.data(), r.z, (size_t) n * 4);
        });
        g.seq += 2;
        std::string e = compare(reference(in.f), o32);
        if (e.empty()) e = compare(reference(in.hf), o16);
        if (e.empty() && memcmp(got.data(), o32[0].data(), (size_t) n * 4)) e = "the sent vector differs";
        if (const int t = g.c.check_err()) e = "timeout at " + std::to_string(t);
        if (!e.empty() && bad.empty()) bad = "replay " + std::to_string(i) + ": " + e;
    }
    bool once = true;
    for (int k = 0; k < g.n(); ++k) {
        G9_CK(hipSetDevice(g.devs[k]));
        once = once && (DGraphs::checking() || (dg[k]->captures() == 1 && dg[k]->replays() == REPLAYS));
        dg[k].reset();
    }
    verdict(bad.empty() && once, tag + ": graph recorded once, 50 replays (fp32, fp16, send)" + (bad.empty() ? once ? "" : " (not one capture)" : " (" + bad + ")"));
}

static void bench(Group & g, const std::string & tag) {
    printf("  bench %s: us a call from the host (launched back to back), GB/s = fp32 bytes of one rank's vector / time\n", tag.c_str());
    for (int n : {3072, 16384, 262144, MAXN}) {
        const int iters = n <= 16384 ? 500 : 50;
        double us[2];
        for (int f16 = 0; f16 < 2; ++f16) {
            std::vector<double> t;
            for (int rep = 0; rep < 7; ++rep) {
                std::atomic<int> ready{0};
                std::vector<double> dt(g.n());
                g.each([&](int k) {
                    Rank & r = g.r[k];
                    G9_CK(hipMemsetAsync(r.x, 0, (size_t) n * 4, r.st));
                    G9_CK(hipMemsetAsync(r.h, 0, (size_t) n * 2, r.st));
                    g.sync(k);
                    ready.fetch_add(1);
                    while (ready.load() < g.n()) std::this_thread::yield();
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int i = 1; i <= iters; ++i) {
                        if (f16) g.c.allreduce_f16(k, r.st, (const __half *) r.h, r.y, n, g.seq + i);
                        else g.c.allreduce_f32(k, r.st, r.x, n, g.seq + i);
                    }
                    g.sync(k);
                    dt[k] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
                });
                g.seq += iters;
                t.push_back(*std::max_element(dt.begin(), dt.end()));
            }
            std::sort(t.begin(), t.end());
            us[f16] = t[t.size() / 2];
        }
        printf("    %7d floats (%5.0f KiB)   fp32 %9.2f us %6.2f GB/s   fp16 %9.2f us %6.2f GB/s\n", n, n / 256.0, us[0], n * 4e-3 / us[0], us[1],
               n * 4e-3 / us[1]);
    }
    verdict(g.c.check_err() == 0, tag + ": bench without a timeout");
}

// 0 -> 1 -> .. : every stage passes on what it got; other sizes each round
static void test_pipeline(const std::vector<int> & devs, int mode, const std::string & tag) {
    Group g(devs, mode);
    const int S = g.n();
    const std::vector<int> sizes = {3072, 5, 16385, MAXN, 1, 3072, 262147, 8, 3072 * 64, 7, 3072, 3072};
    std::vector<std::vector<float>> want;
    for (int n : sizes) want.push_back(rand_f32(n, g_salt++));
    std::vector<std::string> bad(S);
    g.each([&](int k) {
        Rank & r = g.r[k];
        for (size_t i = 0; i < sizes.size(); ++i) {
            const int n = sizes[i];
            const uint32_t seq = (uint32_t) i + 1;
            if (k == 0) up(r.x, want[i].data(), (size_t) n * 4);
            else g.c.recv_f32(k - 1, k, r.st, r.x, n, seq);
            if (k + 1 < S) g.c.send_f32(k, k + 1, r.st, r.x, n, seq);
            g.sync(k);
            std::vector<float> got(n);
            down(got.data(), r.x, (size_t) n * 4);
            if (memcmp(got.data(), want[i].data(), (size_t) n * 4) && bad[k].empty())
                bad[k] = " (stage " + std::to_string(k) + ", round " + std::to_string(i) + " differs)";
        }
    });
    std::string b;
    for (auto & s : bad) b += s;
    if (const int e = g.c.check_err()) b += " (timeout at " + std::to_string(e) + ")";
    verdict(b.empty(), tag + ": pipeline of " + std::to_string(S) + " stages, 12 rounds" + b);

    // 8 sends, the reader 100 ms late: the third must wait, not write over the first
    constexpr int B = 8, n = 3072;
    const std::vector<float> all = rand_f32(B * n, g_salt++);
    std::vector<float> got(B * n);
    const uint32_t s0 = (uint32_t) sizes.size();
    g.each([&](int k) {
        Rank & r = g.r[k];
        if (k == 0) {
            up(r.x, all.data(), all.size() * 4);
            for (int i = 0; i < B; ++i) g.c.send_f32(0, 1, r.st, r.x + i * n, n, s0 + 1 + i);
            g.sync(k);
        } else if (k == 1) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            for (int i = 0; i < B; ++i) g.c.recv_f32(0, 1, r.st, r.x + i * n, n, s0 + 1 + i);
            g.sync(k);
            down(got.data(), r.x, got.size() * 4);
        }
    });
    verdict(g.c.check_err() == 0 && !memcmp(got.data(), all.data(), all.size() * 4), tag + ": 8 sends ahead of a late reader");
}

// rank 1 never comes: rank 0 reports the first number it waited for, and its later all-reduces do not each wait the full time
static void test_timeout(const std::vector<int> & devs, int mode, const std::string & tag) {
    setenv("G9_COMM_TIMEOUT_MS", "500", 1);
    Group g(devs, mode);
    unsetenv("G9_COMM_TIMEOUT_MS");
    const auto t0 = std::chrono::steady_clock::now();
    g.each([&](int k) {
        if (k) return;
        G9_CK(hipMemsetAsync(g.r[0].x, 0, 3072 * 4, g.r[0].st));
        for (uint32_t s = 1; s <= 20; ++s) g.c.allreduce_f32(0, g.r[0].st, g.r[0].x, 3072, s);
        g.sync(0);
    });
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const int e = g.c.check_err();
    char s[128];
    snprintf(s, sizeof s, ": a missing rank ends in an error (number %d, %.0f ms for 20 calls)", e, ms);
    verdict(e == 1 && ms < 5000, tag + s);
}

// startup exchange probe (probe_gpu_link): healthy coherent host memory passes and leaves buffer zeroed;
// disconnected buffers time out cleanly without hanging
static void test_link_probe(int nd) {
    unsetenv("G9_RS_PROBE");
    verdict(ts_probe_enabled(), "probe: G9_RS_PROBE default on");
    setenv("G9_RS_PROBE", "0", 1);
    verdict(!ts_probe_enabled(), "probe: G9_RS_PROBE=0 off");
    setenv("G9_RS_PROBE", "1", 1);
    verdict(ts_probe_enabled(), "probe: G9_RS_PROBE=1 on");
    unsetenv("G9_RS_PROBE");
    if (nd < 2) return;
    const unsigned fl = hipHostMallocCoherent | hipHostMallocPortable | hipHostMallocMapped;
    uint32_t * ha = nullptr, * hb = nullptr;
    G9_CK(hipHostMalloc((void **) &ha, 512, fl));
    G9_CK(hipHostMalloc((void **) &hb, 512, fl));
    memset(ha, 0x55, 512);
    memset(hb, 0x55, 512);
    void * da0 = nullptr, * da1 = nullptr, * db1 = nullptr;
    G9_CK(hipSetDevice(0)); G9_CK(hipHostGetDevicePointer(&da0, ha, 0));
    G9_CK(hipSetDevice(1)); G9_CK(hipHostGetDevicePointer(&da1, ha, 0)); G9_CK(hipHostGetDevicePointer(&db1, hb, 0));

    const LinkProbeResult p01 = probe_gpu_link(0, 1, da0, da1, 256, 2000);
    bool z01 = true;
    for (int i = 0; i < 64; ++i) if (ha[i] != 0u) z01 = false;
    char msg[160];
    snprintf(msg, sizeof msg, "probe: host 0 -> 1 passes (%.1f us) and restores zeros", p01.us);
    verdict(p01.ok && p01.code == 0 && z01, msg);

    const LinkProbeResult p10 = probe_gpu_link(1, 0, da1, da0, 256, 2000);
    bool z10 = true;
    for (int i = 0; i < 64; ++i) if (ha[i] != 0u) z10 = false;
    snprintf(msg, sizeof msg, "probe: host 1 -> 0 passes (%.1f us) and restores zeros", p10.us);
    verdict(p10.ok && p10.code == 0 && z10, msg);

    // Disjoint buffers simulate a silently dropped cross-card write (e.g. broken cross-root-port P2P)
    const auto t0 = std::chrono::steady_clock::now();
    const LinkProbeResult bad = probe_gpu_link(0, 1, da0, db1, 256, 200);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    snprintf(msg, sizeof msg, "probe: disjoint buffer times out cleanly (code %d, %.0f ms, %s)", bad.code, ms, bad.detail.c_str());
    verdict(!bad.ok && bad.code == 1 && ms >= 100 && ms < 2000, msg);

    G9_CK(hipHostFree(ha));
    G9_CK(hipHostFree(hb));
    G9_CK(hipSetDevice(0));
}

int main(int argc, char ** argv) {
    bool do_bench = true;
    int only = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--no-bench")) do_bench = false;
        else if (!strcmp(argv[i], "--n") && i + 1 < argc) only = atoi(argv[++i]);
        else { fprintf(stderr, "usage: g9-comm-n-test [--no-bench] [--n 2|3|4|6|8]\n"); return 2; }
    }
    int nd = 0;
    if (hipGetDeviceCount(&nd) != hipSuccess || nd < 1) { fprintf(stderr, "g9-comm-n-test: no HIP device\n"); return 2; }
    printf("%d card(s)\n", nd);
    test_link_probe(nd);
    std::string gpu, virt;
    for (int N : {2, 3, 4, 6, 8}) {
        if (only && N != only) continue;
        std::vector<int> devs(N);
        for (int r = 0; r < N; ++r) devs[r] = r % nd;
        const char * e = getenv("G9_COMM_HOST_SYNC");
        const bool real = nd >= N && !(e && atoi(e));
        (real ? gpu : virt) += " " + std::to_string(N);
        for (int mode : real ? std::vector<int>{2, 1, 0} : std::vector<int>{0}) {
            const std::string tag = "N=" + std::to_string(N) + (real ? " GPU, P2P mode " + std::to_string(mode) : " host-sync");
            printf("%s\n", tag.c_str());
            {
                Group g(devs, mode);
                if (g.c.host_sync() == real) { verdict(false, tag + ": the wrong path"); continue; }
                test_reduce(g, tag);
                if (real) test_graph(g, tag);
                if (real && do_bench) bench(g, tag);
            }
            test_wrap(devs, mode, tag);
            if (N <= 4) test_pipeline(devs, mode, tag);
            if (N == 2) test_timeout(devs, mode, tag);
        }
    }
    printf("g9-comm-n-test %s: %d passed, %d failed; N on the GPU path:%s; host-sync only:%s\n", g_fail ? "FAIL" : "PASS", g_pass, g_fail,
           gpu.empty() ? " none" : gpu.c_str(), virt.empty() ? " none" : virt.c_str());
    return g_fail != 0 || g_pass == 0;
}
