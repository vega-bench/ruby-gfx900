// g9-kv-rotor-test - the low-bit rotated KV cache (src/kernels/kv_rotor.h): checks, quality on synthetic outlier-heavy K / V, speed.
//
//   g9-kv-rotor-test [--cpu] [--no-bench] [--dev N]
//     --cpu        no card: the rotation, the row formats and the quality table, on the host reference alone
//     --no-bench   everything but the timings
//
// Checks on the card: rotated, stored and dequantised values equal the host reference bit for bit; attention equals a double precision
// softmax over the host's rows within 2e-5 of the largest |v|; a recorded HIP graph follows *d_pos. Exit status 1 if any check fails.
//
// Without the engine:  hipcc -std=c++17 -O3 --offload-arch=gfx900 -Isrc/core -Isrc/kernels tools/g9-kv-rotor-test.cpp src/kernels/kv_rotor.hip
#include "device.h"
#include "kv_rotor.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <random>
#include <string>
#include <vector>

using namespace g9;

namespace {

int g_fail = 0, g_ok = 0;
void check(bool ok, const char * what, const std::string & arg) {
    ++(ok ? g_ok : g_fail);
    if (!ok) printf("FAIL  %s  [%s]\n", what, arg.c_str());
}

const char * type_name(KvQuantType t) { return t == KvQuantType::F16 ? "f16" : t == KvQuantType::Q8_0 ? "q8_0" : "rotor4"; }
constexpr KvQuantType TYPES[3] = {KvQuantType::F16, KvQuantType::Q8_0, KvQuantType::ROTOR4};

template <class T> struct Dev {
    T * p = nullptr;
    size_t n = 0;
    explicit Dev(size_t n_) : n(n_) { if (n) G9_CK(hipMalloc((void **) &p, n * sizeof(T))); }
    explicit Dev(const std::vector<T> & v) : Dev(v.size()) { if (n) G9_CK(hipMemcpy(p, v.data(), n * sizeof(T), hipMemcpyHostToDevice)); }
    ~Dev() { if (p) (void) hipFree(p); }
    Dev(const Dev &) = delete;
    Dev & operator=(const Dev &) = delete;
    std::vector<T> get() const {
        std::vector<T> v(n);
        if (n) G9_CK(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
        return v;
    }
};

std::vector<float> gauss(size_t n, uint32_t seed, float sd = 1.0f) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d(0.0f, sd);
    std::vector<float> v(n);
    for (float & x : v) x = d(g);
    return v;
}

// ---- a cache on the host, written by the reference
struct HostCache {
    KvRotorCache c;   // device pointers unused
    std::vector<uint8_t> k, v;
    std::vector<uint16_t> kf, vf;
    HostCache(const KvRotorCache & c_, int n_ctx, bool win) : c(c_) {
        k.assign(kv_rotor_cache_bytes(c, n_ctx), 0); v = k;
        if (win) { kf.assign(kv_rotor_window_bytes(c) / 2, 0); vf = kf; }
    }
    void store(const float * kx, const float * vx, int T, int p0) {
        const size_t rb = kv_rotor_row_bytes(c.type, c.D);
        std::vector<float> r(c.D);
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < c.n_kvh; ++h)
                for (int s = 0; s < 2; ++s) {
                    const size_t in = ((size_t) t * c.n_kvh + h) * c.D;
                    kv_rotor_ref_rotate((s ? vx : kx) + in, r.data(), c.D, h, c.p);
                    kv_rotor_ref_pack(c.type, r.data(), c.D, (s ? v : k).data() + ((size_t) (p0 + t) * c.n_kvh + h) * rb);
                    if (!kf.empty()) {
                        uint16_t * w = (s ? vf : kf).data() + ((size_t) kvr_win_row(p0 + t, c.p.n_sink, c.p.n_ring) * c.n_kvh + h) * c.D;
                        for (int i = 0; i < c.D; ++i) w[i] = kvr_f2h(r[i]);
                    }
                }
    }
    // the rotated row the attention of a step with n_kv keys reads for token t
    void row(bool is_v, int t, int h, int n_kv, float * x) const {
        if (!kf.empty() && (t < c.p.n_sink || t >= n_kv - c.p.n_recent)) {
            const uint16_t * w = (is_v ? vf : kf).data() + ((size_t) kvr_win_row(t, c.p.n_sink, c.p.n_ring) * c.n_kvh + h) * c.D;
            for (int i = 0; i < c.D; ++i) x[i] = kvr_h2f(w[i]);
            return;
        }
        kv_rotor_ref_unpack(c.type, (is_v ? v : k).data() + ((size_t) t * c.n_kvh + h) * kv_rotor_row_bytes(c.type, c.D), c.D, x);
    }
    // one q head (not rotated); prob: the softmax over the used keys, in their order
    void attn(const float * q, int h, float scale, int n_kv, const std::vector<int> * idx, float * out, std::vector<double> * prob = nullptr) const {
        const int D = c.D, n = idx ? (int) idx->size() : n_kv;
        std::vector<float> qr(D), x(D);
        kv_rotor_ref_rotate(q, qr.data(), D, h, c.p);
        std::vector<int> ts;
        std::vector<double> s;
        for (int j = 0; j < n; ++j) {
            const int t = idx ? (*idx)[j] : j;
            if (t < 0 || t >= n_kv) continue;
            row(false, t, h, n_kv, x.data());
            double d = 0;
            for (int i = 0; i < D; ++i) d += (double) (qr[i] * scale) * x[i];
            ts.push_back(t); s.push_back(d);
        }
        double m = -INFINITY, l = 0;
        for (double d : s) m = std::max(m, d);
        for (double & d : s) l += d = std::exp(d - m);
        std::vector<double> o(D, 0.0);
        for (size_t j = 0; j < s.size(); ++j) {
            s[j] /= l;
            row(true, ts[j], h, n_kv, x.data());
            for (int i = 0; i < D; ++i) o[i] += s[j] * x[i];
        }
        for (int i = 0; i < D; ++i) x[i] = (float) o[i];
        kv_rotor_ref_inv_rotate(x.data(), out, D, h, c.p);
        if (prob) *prob = s;
    }
};

KvRotorCache shape(KvQuantType t, int D, int n_kvh, int stages) {
    KvRotorCache c;
    c.type = t; c.D = D; c.n_kvh = n_kvh; c.p.n_stage = stages;
    return c;
}

// the device cache of the same shape
struct DevCache {
    KvRotorCache c;
    Dev<uint8_t> k, v;
    Dev<uint16_t> kf, vf;
    DevCache(const KvRotorCache & c_, int n_ctx, bool win)
        : c(c_), k(kv_rotor_cache_bytes(c_, n_ctx)), v(k.n), kf(win ? kv_rotor_window_bytes(c_) / 2 : 0), vf(kf.n) {
        G9_CK(hipMemset(k.p, 0, k.n)); G9_CK(hipMemset(v.p, 0, v.n));
        if (win) { G9_CK(hipMemset(kf.p, 0, kf.n * 2)); G9_CK(hipMemset(vf.p, 0, vf.n * 2)); }
        c.k = k.p; c.v = v.p; c.kf = kf.p; c.vf = vf.p;
    }
};

// ---- host checks
void test_host() {
    for (uint32_t h = 0; h < 65536; ++h) {
        const float f = kvr_h2f((uint16_t) h);
        if (std::isnan(f)) continue;
        if (kvr_f2h(f) != h) { check(false, "f16 -> f32 -> f16", std::to_string(h)); break; }
    }
    check(kvr_f2h(1.00048828125f) == 0x3c00 && kvr_f2h(1.00146484375f) == 0x3c02 && kvr_f2h(65519.0f) == 0x7bff &&
          kvr_f2h(65520.0f) == 0x7c00 && kvr_f2h(2.98023223876953125e-8f) == 0 && kvr_f2h(8.94069671630859375e-8f) == 2, "f32 -> f16 ties", "");
    double worst = 0;
    for (int D : {128, 256})
        for (int stage = -1; stage < 0 || (4 << stage) <= D; ++stage)
            for (int kvh : {0, 1, 7}) {
                KvRotorParams p;
                p.n_stage = stage; p.seed = 3;
                std::vector<float> R((size_t) D * D), e(D), b(D);   // row i: R e_i
                double inv = 0;
                for (int i = 0; i < D; ++i) {
                    std::fill(e.begin(), e.end(), 0.0f); e[i] = 1.0f;
                    kv_rotor_ref_rotate(e.data(), &R[(size_t) i * D], D, kvh, p);
                    kv_rotor_ref_inv_rotate(&R[(size_t) i * D], b.data(), D, kvh, p);
                    for (int j = 0; j < D; ++j) inv = std::max(inv, (double) std::fabs(b[j] - e[j]));
                }
                double dev = 0;
                for (int i = 0; i < D; ++i)
                    for (int j = 0; j < D; ++j) {
                        double s = 0;
                        for (int d = 0; d < D; ++d) s += (double) R[(size_t) i * D + d] * R[(size_t) j * D + d];
                        dev = std::max(dev, std::fabs(s - (i == j)));
                    }
                worst = std::max(worst, std::max(dev, inv));
                check(dev < 1e-6 && inv < 1e-6, "R^T R = I", "D " + std::to_string(D) + " stages " + std::to_string(stage));
            }
    printf("rotation: max |R^T R - I| and |R^T R e - e| %.2e\n", worst);
    for (KvQuantType t : TYPES)
        for (int D : {128, 256}) {
            const auto x = gauss(D, 5);
            std::vector<uint8_t> row(kv_rotor_row_bytes(t, D));
            std::vector<float> y(D);
            kv_rotor_ref_pack_unpack(t, x.data(), D, row.data(), y.data());
            bool ok = true;
            for (int g = 0; g < D; g += KV_ROTOR_GROUP) {
                float lo = x[g], hi = x[g], am = 0;
                for (int i = g; i < g + KV_ROTOR_GROUP; ++i) { lo = std::min(lo, x[i]); hi = std::max(hi, x[i]); am = std::max(am, std::fabs(x[i])); }
                // half a step, and the rounding of scale and zero to halves
                const float tol = t == KvQuantType::F16 ? am / 2048 : t == KvQuantType::Q8_0 ? am / 127 * 0.5f + am / 1000 : (hi - lo) / 15 * 0.5f + am / 500;
                for (int i = g; i < g + KV_ROTOR_GROUP; ++i) ok &= std::fabs(x[i] - y[i]) <= tol;
            }
            check(ok, "pack / unpack error", std::string(type_name(t)) + " D " + std::to_string(D));
        }
}

// ---- synthetic K / V like a trained model's: a few channels carry a bias and a spread ~20x the others', shared by all tokens; keys and
// queries also share a few latent directions, so that attention has something to pick
struct Synth { std::vector<float> k, v, q; };
Synth synth(int D, int n, int nq, int nout, float spike, uint32_t seed) {
    std::mt19937 g(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    constexpr int R = 16;
    Synth s;
    s.k.resize((size_t) n * D); s.v.resize((size_t) n * D); s.q.resize((size_t) nq * D);
    std::vector<float> dir(R * D);
    for (float & x : dir) x = nd(g);
    std::vector<int> ch(D);
    for (int i = 0; i < D; ++i) ch[i] = i;
    std::shuffle(ch.begin(), ch.end(), g);
    std::vector<float> bias(D, 0.0f), sd(D, 1.0f);
    for (int i = 0; i < nout; ++i) { bias[ch[i]] = (g() & 1 ? spike : -spike); sd[ch[i]] = 0.1f * spike; }
    const auto fill = [&](std::vector<float> & x, int rows, float strength, bool out) {
        for (int t = 0; t < rows; ++t) {
            const int r = (int) (g() % R);
            for (int d = 0; d < D; ++d) x[(size_t) t * D + d] = (out ? bias[d] + sd[d] * nd(g) : nd(g)) + strength * dir[(size_t) r * D + d];
        }
    };
    fill(s.k, n, 1.0f, true);
    fill(s.v, n, 1.0f, true);
    fill(s.q, nq, 1.0f, false);
    return s;
}

// against exact f32 attention: means over the queries of 1 - cos, the largest error of an output dim, KL; and the worst query's
struct Quality { double cos = 0, cos_worst = 0, maxe = 0, maxe_worst = 0, kl = 0; };
// adds one draw's nq queries to r, weighted w each. The host's rows; the card's are the same (test_store)
void quality(Quality & r, double w, const Synth & s, int D, int n, int nq, KvQuantType t, int stage) {
    KvRotorCache c = shape(t, D, 1, stage);
    HostCache hc(c, n, false);
    hc.store(s.k.data(), s.v.data(), n, 0);
    const float scale = 1.0f / std::sqrt((float) D);
    std::vector<float> o(D);
    std::vector<double> p;
    for (int i = 0; i < nq; ++i) {
        const float * q = &s.q[(size_t) i * D];
        std::vector<double> pe(n), oe(D, 0.0);
        double m = -INFINITY, l = 0;
        for (int j = 0; j < n; ++j) {
            double d = 0;
            for (int x = 0; x < D; ++x) d += (double) q[x] * s.k[(size_t) j * D + x];
            pe[j] = d * scale; m = std::max(m, pe[j]);
        }
        for (double & x : pe) l += x = std::exp(x - m);
        for (int j = 0; j < n; ++j) { pe[j] /= l; for (int x = 0; x < D; ++x) oe[x] += pe[j] * s.v[(size_t) j * D + x]; }
        hc.attn(q, 0, scale, n, nullptr, o.data(), &p);
        double kl = 0, ab = 0, aa = 0, bb = 0, me = 0;
        for (int j = 0; j < n; ++j) if (pe[j] > 0) kl += pe[j] * std::log(pe[j] / std::max(p[j], 1e-300));
        for (int x = 0; x < D; ++x) { ab += oe[x] * o[x]; aa += oe[x] * oe[x]; bb += (double) o[x] * o[x]; me = std::max(me, std::fabs(oe[x] - o[x])); }
        const double cs = 1 - ab / std::sqrt(aa * bb);
        r.cos += w * cs; r.cos_worst = std::max(r.cos_worst, cs);
        r.maxe += w * me; r.maxe_worst = std::max(r.maxe_worst, me);
        r.kl += w * kl;
    }
}
void test_quality() {
    struct Row { const char * name; KvQuantType t; int stage; };
    const Row rows[] = {{"f16", KvQuantType::F16, -1}, {"q8_0", KvQuantType::Q8_0, -1}, {"q4 unrotated", KvQuantType::ROTOR4, -1},
                        {"rotor4, SO(4) only", KvQuantType::ROTOR4, 0}, {"rotor4, 2 stages", KvQuantType::ROTOR4, 2}, {"rotor4, 4 stages", KvQuantType::ROTOR4, 4}};
    constexpr int N = 1024, NQ = 32, DRAWS = 8, NR = 6;   // a draw: other outlier channels, keys and queries
    for (int D : {128, 256})
        for (int nout : {0, D / 64, D / 32}) {
            Quality q[NR];
            for (int i = 0; i < DRAWS; ++i) {
                const Synth s = synth(D, N, NQ, nout, 20.0f, 1000 * i + D + nout);
                for (int r = 0; r < NR; ++r) quality(q[r], 1.0 / (DRAWS * NQ), s, D, N, NQ, rows[r].t, rows[r].stage);
            }
            printf("\nquality: D %d, %d keys, %d outlier channels of 20x, %d queries\n  %-20s %11s %11s %11s %11s %11s\n", D, N, nout, DRAWS * NQ,
                   "rows", "1 - cos", "(worst)", "max err", "(worst)", "KL");
            for (int r = 0; r < NR; ++r)
                printf("  %-20s %11.3e %11.3e %11.4f %11.4f %11.3e\n", rows[r].name, q[r].cos, q[r].cos_worst, q[r].maxe, q[r].maxe_worst, q[r].kl);
            if (nout) {
                const Quality & q4 = q[2], & r4 = q[NR - 1];
                printf("  rotor4 against unrotated q4: KL / %.1f, 1 - cos / %.1f, max err / %.1f\n", q4.kl / r4.kl, q4.cos / r4.cos, q4.maxe / r4.maxe);
                check(r4.kl * 2 < q4.kl && r4.cos * 2 < q4.cos && r4.maxe * 1.25 < q4.maxe, "rotor4 beats unrotated q4", "D " + std::to_string(D));
            }
        }
    printf("\n");
}

// ---- checks on the card
template <class T> bool same(const std::vector<T> & a, const std::vector<T> & b) { return a.size() == b.size() && !memcmp(a.data(), b.data(), a.size() * sizeof(T)); }

void test_store(hipStream_t st) {
    for (KvQuantType t : TYPES)
        for (int D : {128, 256})
            for (int n_kvh : {1, 3})
                for (int stage : {-1, 0, 2, 4, D == 128 ? 5 : 6}) {
                    KvRotorCache c = shape(t, D, n_kvh, stage);
                    c.p.n_ring = 80; c.p.seed = 5;
                    const bool win = t != KvQuantType::F16;
                    const std::string arg = std::string(type_name(t)) + " D " + std::to_string(D) + " kvh " + std::to_string(n_kvh) + " stages " + std::to_string(stage);
                    constexpr int N = 200;
                    const Synth s = synth(D, N * n_kvh, 1, 4, 20.0f, 7);
                    HostCache hc(c, N, win);
                    DevCache dc(c, N, win);
                    // prefill past the ring's length, a short batch, single tokens at a position the card reads
                    const Dev<float> k(s.k), v(s.v);
                    Dev<int> pos(1);
                    const size_t tok = (size_t) n_kvh * D;
                    int p = 0;
                    for (int T : {130, 37}) {
                        kv_rotor_store_f32(st, dc.c, k.p + p * tok, v.p + p * tok, T, p);
                        hc.store(&s.k[p * tok], &s.v[p * tok], T, p);
                        p += T;
                    }
                    for (; p < N; ++p) {
                        G9_CK(hipStreamSynchronize(st));
                        G9_CK(hipMemcpy(pos.p, &p, 4, hipMemcpyHostToDevice));
                        kv_rotor_store_f32(st, dc.c, k.p + p * tok, v.p + p * tok, 1, -1, pos.p);
                        hc.store(&s.k[p * tok], &s.v[p * tok], 1, p);
                    }
                    Dev<float> x(3 * tok), xr(3 * tok), qr((size_t) n_kvh * 2 * D), qb(qr.n);
                    kv_rotor_dequant_row(st, dc.c, true, 100, 3, x.p);
                    kv_rotor_dequant_row(st, dc.c, false, 100, 3, xr.p, true);
                    kv_rotor_rotate_q(st, dc.c, k.p, qr.p, 2);
                    kv_rotor_rotate_q(st, dc.c, qr.p, qb.p, 2, true);
                    G9_CK(hipStreamSynchronize(st));
                    check(same(dc.k.get(), hc.k) && same(dc.v.get(), hc.v), "stored rows, card = host", arg);
                    if (win) check(same(dc.kf.get(), hc.kf) && same(dc.vf.get(), hc.vf), "fp16 window, card = host", arg);
                    std::vector<float> wx(x.n), wr(xr.n), wq(qr.n), wb(qr.n);
                    for (size_t r = 0; r < 3 * (size_t) n_kvh; ++r) {
                        const size_t at = (100 * (size_t) n_kvh + r) * kv_rotor_row_bytes(t, D);
                        kv_rotor_ref_unpack(t, &hc.v[at], D, &wx[r * D]);
                        kv_rotor_ref_inv_rotate(&wx[r * D], &wx[r * D], D, (int) (r % n_kvh), c.p);
                        kv_rotor_ref_unpack(t, &hc.k[at], D, &wr[r * D]);
                    }
                    for (int h = 0; h < n_kvh * 2; ++h) {
                        kv_rotor_ref_rotate(&s.k[(size_t) h * D], &wq[(size_t) h * D], D, h / 2, c.p);
                        kv_rotor_ref_inv_rotate(&wq[(size_t) h * D], &wb[(size_t) h * D], D, h / 2, c.p);
                    }
                    check(same(x.get(), wx) && same(xr.get(), wr), "dequantised rows, card = host", arg);
                    check(same(qr.get(), wq) && same(qb.get(), wb), "rotated q, card = host", arg);
                }
}

double attn_err(const std::vector<float> & got, const std::vector<float> & want, const std::vector<float> & v) {
    double e = 0, m = 0;
    for (float x : v) m = std::max(m, (double) std::fabs(x));
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) return INFINITY;
        e = std::max(e, (double) std::fabs(got[i] - want[i]));
    }
    return e / m;
}

void test_attn(hipStream_t st) {
    double worst = 0;
    constexpr int N = 1500;
    std::mt19937 g(11);
    for (KvQuantType t : TYPES)
        for (int D : {128, 256})
            for (int G : {1, 2, 8})
                for (int win = 0; win < (t == KvQuantType::F16 ? 1 : 2); ++win) {
                    const int n_kvh = G == 8 ? 1 : 2, Hq = n_kvh * G;
                    KvRotorCache c = shape(t, D, n_kvh, t == KvQuantType::ROTOR4 ? 4 : -1);
                    const Synth s = synth(D, N * n_kvh, Hq, 4, 20.0f, 21);
                    HostCache hc(c, N, win);
                    DevCache dc(c, N, win);
                    const Dev<float> k(s.k), v(s.v), q(s.q);
                    Dev<float> qr(s.q.size()), out(s.q.size()), part(kv_rotor_part_bytes(c, G, KV_ROTOR_MAX_CHUNKS) / 4);
                    Dev<int> pos(1);
                    const float scale = 1.0f / std::sqrt((float) D);
                    const size_t tok = (size_t) n_kvh * D;
                    int have = 0;
                    kv_rotor_rotate_q(st, dc.c, q.p, qr.p, G);
                    // growing prefixes, so that the window is at its place each time
                    for (int n : {1, 3, 70, 333, N}) {
                        kv_rotor_store_f32(st, dc.c, k.p + have * tok, v.p + have * tok, n - have, have);
                        hc.store(&s.k[have * tok], &s.v[have * tok], n - have, have);
                        have = n;
                        // every other key, shuffled, with entries to be skipped
                        std::vector<int> idx;
                        for (int i = 0; i < n; i += 2) idx.push_back(i);
                        idx.push_back(-1); idx.push_back(n); idx.push_back(N + 5);
                        std::shuffle(idx.begin(), idx.end(), g);
                        const Dev<int> di(idx);
                        const int last = n - 1;
                        G9_CK(hipStreamSynchronize(st));
                        G9_CK(hipMemcpy(pos.p, &last, 4, hipMemcpyHostToDevice));
                        for (int sparse = 0; sparse < 2; ++sparse)
                            for (int nch : {1, 7, kv_rotor_chunks(c, G, n)}) {
                                const bool dev = nch == 7;
                                kv_rotor_attn_decode(st, dc.c, qr.p, G, scale, dev ? -1 : last, dev ? pos.p : nullptr, sparse ? di.p : nullptr, (int) idx.size(), nch, part.p, out.p);
                                G9_CK(hipStreamSynchronize(st));
                                std::vector<float> want(s.q.size());
                                for (int h = 0; h < Hq; ++h) hc.attn(&s.q[(size_t) h * D], h / G, scale, n, sparse ? &idx : nullptr, &want[(size_t) h * D]);
                                const double e = attn_err(out.get(), want, s.v);
                                worst = std::max(worst, e);
                                char a[160];
                                snprintf(a, sizeof a, "%s D %d G %d window %d keys %d %s chunks %d: %.2e", type_name(t), D, G, win, n, sparse ? "sparse" : "dense", nch, e);
                                check(e < 2e-5, "attention, card = host", a);
                            }
                    }
                }
    printf("attention: largest error against double precision %.2e of max |v|\n", worst);
}

// a decode step (store, rotate q, attend) recorded once and replayed at each position
void test_graph(hipStream_t st) {
    constexpr int D = 256, G = 8, N = 300, P0 = 280;
    KvRotorCache c = shape(KvQuantType::ROTOR4, D, 1, 4);
    const Synth s = synth(D, N, G, 4, 20.0f, 31);
    HostCache hc(c, N, true);
    DevCache dc(c, N, true);
    const Dev<float> k(s.k), v(s.v), q(s.q);
    Dev<float> kx(D), vx(D), qr(s.q.size()), out(s.q.size());
    Dev<int> pos(1);
    const float scale = 1.0f / 16;
    const int nch = kv_rotor_chunks(c, G, N);
    Dev<float> part(kv_rotor_part_bytes(c, G, nch) / 4);
    kv_rotor_store_f32(st, dc.c, k.p, v.p, P0, 0);
    hc.store(s.k.data(), s.v.data(), P0, 0);
    G9_CK(hipStreamSynchronize(st));
    hipGraph_t gr = nullptr;
    hipGraphExec_t ge = nullptr;
    G9_CK(hipStreamBeginCapture(st, hipStreamCaptureModeRelaxed));
    kv_rotor_store_f32(st, dc.c, kx.p, vx.p, 1, 0, pos.p);
    kv_rotor_rotate_q(st, dc.c, q.p, qr.p, G);
    kv_rotor_attn_decode(st, dc.c, qr.p, G, scale, 0, pos.p, nullptr, 0, nch, part.p, out.p);
    G9_CK(hipStreamEndCapture(st, &gr));
    G9_CK(hipGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
    for (int p = P0; p < N; ++p) {
        G9_CK(hipMemcpy(pos.p, &p, 4, hipMemcpyHostToDevice));
        G9_CK(hipMemcpy(kx.p, &s.k[(size_t) p * D], D * 4, hipMemcpyHostToDevice));
        G9_CK(hipMemcpy(vx.p, &s.v[(size_t) p * D], D * 4, hipMemcpyHostToDevice));
        G9_CK(hipGraphLaunch(ge, st));
        G9_CK(hipStreamSynchronize(st));
        hc.store(&s.k[(size_t) p * D], &s.v[(size_t) p * D], 1, p);
        std::vector<float> want(s.q.size());
        for (int h = 0; h < G; ++h) hc.attn(&s.q[(size_t) h * D], 0, scale, p + 1, nullptr, &want[(size_t) h * D]);
        check(attn_err(out.get(), want, s.v) < 2e-5, "graph replay", "pos " + std::to_string(p));
    }
    check(same(dc.k.get(), hc.k) && same(dc.kf.get(), hc.kf), "graph replay, stored rows", "");
    G9_CK(hipGraphExecDestroy(ge));
    G9_CK(hipGraphDestroy(gr));
}

// ---- speed
double bench_us(hipStream_t st, const std::function<void()> & f) {
    constexpr int INNER = 20, REPS = 7;
    std::vector<double> us;
    for (int i = 0; i < INNER; ++i) f();   // warm
    G9_CK(hipStreamSynchronize(st));
    for (int r = 0; r < REPS; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < INNER; ++i) f();
        G9_CK(hipStreamSynchronize(st));
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / INNER);
    }
    std::sort(us.begin(), us.end());
    return us[REPS / 2];
}
void bench(hipStream_t st) {
    constexpr int NMAX = 131072, BATCH = 1024, SPARSE = 2048;
    printf("\ndecode attention, one KV head, us a step (rotate q + scan + combine), median of 7 x 20\n"
           "GB/s: K + V rows loaded, a load serving up to 4 q heads; f16-eq: the same keys as f16 rows; q8_0 and rotor4 with the fp16 window\n");
    printf("  %4s %3s %-13s %-7s %9s %8s %8s %8s\n", "D", "G", "keys", "rows", "us", "vs f16", "GB/s", "f16-eq");
    std::mt19937 g(3);
    for (int D : {128, 256})
        for (int G : {1, 16}) {
            const auto xk = gauss((size_t) BATCH * D, 1), xq = gauss((size_t) G * D, 2);
            const Dev<float> k(xk), q(xq);
            Dev<float> qr(xq.size()), out(xq.size());
            struct Case { int n; bool sparse; };
            double f16[4] = {0, 0, 0, 0};
            for (KvQuantType t : TYPES) {
                const KvRotorCache c = shape(t, D, 1, t == KvQuantType::ROTOR4 ? 4 : -1);
                DevCache dc(c, NMAX, t != KvQuantType::F16);
                for (int p = 0; p < NMAX; p += BATCH) kv_rotor_store_f32(st, dc.c, k.p, k.p, BATCH, p);
                std::vector<int> idx(SPARSE);
                for (int & i : idx) i = (int) (g() % NMAX);
                const Dev<int> di(idx);
                Dev<float> part(kv_rotor_part_bytes(c, G, KV_ROTOR_MAX_CHUNKS) / 4);
                int ci = 0;
                for (const Case cs : {Case{16384, false}, Case{65536, false}, Case{NMAX, false}, Case{NMAX, true}}) {
                    const int keys = cs.sparse ? SPARSE : cs.n, nch = kv_rotor_chunks(c, G, keys);
                    const double us = bench_us(st, [&] {
                        kv_rotor_rotate_q(st, dc.c, q.p, qr.p, G);
                        kv_rotor_attn_decode(st, dc.c, qr.p, G, 1.0f / std::sqrt((float) D), cs.n - 1, nullptr, cs.sparse ? di.p : nullptr, SPARSE, nch, part.p, out.p);
                    });
                    const double packs = G == 1 ? 1 : G / 4, gb = packs * keys * 2 / us * 1e-3;
                    if (t == KvQuantType::F16) f16[ci] = us;
                    const std::string nm = cs.sparse ? "2048 of 128K" : std::to_string(cs.n / 1024) + "K";
                    printf("  %4d %3d %-13s %-7s %9.1f %7.2fx %8.1f %8.1f\n", D, G, nm.c_str(), type_name(t), us, f16[ci] / us,
                           gb * (double) kv_rotor_row_bytes(t, D), gb * (double) kv_rotor_row_bytes(KvQuantType::F16, D));
                    ++ci;
                }
            }
        }
}

} // namespace

int main(int argc, char ** argv) {
    bool cpu = false, nobench = false;
    int dev = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--cpu") cpu = true;
        else if (a == "--no-bench") nobench = true;
        else if (a == "--dev" && i + 1 < argc) dev = atoi(argv[++i]);
        else { fprintf(stderr, "usage: %s [--cpu] [--no-bench] [--dev N]\n", argv[0]); return 2; }
    }
    test_host();
    test_quality();
    if (!cpu) {
        G9_CK(hipSetDevice(dev));
        hipStream_t st;
        G9_CK(hipStreamCreate(&st));
        test_store(st);
        test_attn(st);
        test_graph(st);
        if (!nobench) bench(st);
        G9_CK(hipStreamDestroy(st));
    }
    printf("\n%d checks passed, %d failed%s\n", g_ok, g_fail, cpu ? " (host only: the kernels did not run)" : "");
    return g_fail ? 1 : 0;
}
