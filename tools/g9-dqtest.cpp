// g9-dqtest MODEL.gguf: the prefill GEMM path against ggml's CPU dequantisers (ruby). For every matrix: dq_f16 rows
// (both orientations) vs to_float -> fp16 on sampled rows; then Gemm::run on 16 random columns vs a CPU dot product
// of the same fp16 values. Layout from G9_LAYOUT / G9_R4 as in the engine.
// g9-dqtest --fused: thorough numerical accuracy check comparing G9_GEMM_FUSED=1 vs 0 (and FP64 CPU reference) across
// Q4_K, Q5_K, Q6_K, Q8_0 (v4 and ROW), nt in {32, 64, 128, 256, 512, 1024}, K in {2048, 4096, 5120, 8192}, plus
// run_multi_h (x_trans false/true), stacked groups with begin()/prefetch(), and odd-N / odd-K edge cases.
#include "gguf_file.h"
#include "model.h"
#include "gemm.h"
#include "device.h"
#include "repack.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

using namespace g9;

static float h2f(uint16_t h) { return ggml_fp16_to_fp32(h); }
static uint16_t f2h(float x) { return ggml_fp32_to_fp16(x); }

static std::vector<uint8_t> synth_weights(ggml_type type, int64_t K, int64_t N, uint32_t seed) {
    const size_t bs = ggml_type_size(type);
    std::vector<uint8_t> raw((size_t) N * ggml_row_size(type, K));
    std::mt19937 rng(seed);
    const float max_d = type == GGML_TYPE_Q6_K ? 5e-4f : type == GGML_TYPE_Q5_K ? 1e-3f : type == GGML_TYPE_Q4_K ? 2e-3f : 4e-3f;
    std::uniform_real_distribution<float> sd(max_d * 0.05f, max_d);
    auto put_h = [&](size_t at, float v) {
        const uint16_t h = f2h(v);
        memcpy(raw.data() + at, &h, 2);
    };
    for (size_t at = 0; at < raw.size(); at += bs) {
        for (size_t i = 0; i < bs; ++i) raw[at + i] = (uint8_t) rng();
        if (type == GGML_TYPE_Q6_K) {
            put_h(at + bs - 2, sd(rng));
        } else {
            put_h(at, sd(rng));
            if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) put_h(at + 2, sd(rng));
        }
    }
    return raw;
}

static bool check_outputs(const float * ref, const float * fused, int64_t n, double & max_abs, double & cos_sim, double & rel_l2) {
    double dot = 0, nr = 0, nf = 0, diff2 = 0;
    max_abs = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (!std::isfinite(fused[i]) || !std::isfinite(ref[i])) return false;
        const double r = ref[i], f = fused[i], d = fabs(f - r);
        max_abs = std::max(max_abs, d);
        dot += r * f; nr += r * r; nf += f * f; diff2 += d * d;
    }
    cos_sim = (nr > 0 && nf > 0) ? dot / (sqrt(nr) * sqrt(nf)) : 1.0;
    rel_l2 = (nr > 0) ? sqrt(diff2 / nr) : sqrt(diff2);
    return true;
}

static int run_fused_test() {
    // Compare G9_GEMM_FUSED=1 vs G9_GEMM_FUSED=0 on the FP16 path (dq_f16 + rocBLAS).
    setenv("G9_GEMM_I8", "0", 1);
    hipStream_t st;
    G9_CK(hipStreamCreate(&st));
    Gemm gm_ref(st), gm_fused(st);
    gm_ref.set_skinny(false);   gm_ref.set_fused(false);
    gm_fused.set_skinny(false); gm_fused.set_fused(true);

    constexpr std::array<ggml_type, 4> types = {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0};
    constexpr std::array<int64_t, 4> ks = {2048, 4096, 5120, 8192};
    constexpr std::array<int, 6> nts = {32, 64, 128, 256, 512, 1024};

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    int total = 0, failed = 0;

    auto upload_mat = [](const V4Layout & L, const std::vector<uint8_t> & raw, DevBuf & buf) -> DevMat {
        buf.alloc(L.bytes);
        if (L.row) {
            G9_CK(hipMemcpy(buf.p, raw.data(), L.bytes, hipMemcpyHostToDevice));
        } else {
            std::vector<uint8_t> packed(L.bytes);
            v4_pack(L, raw.data(), packed.data());
            G9_CK(hipMemcpy(buf.p, packed.data(), packed.size(), hipMemcpyHostToDevice));
        }
        return DevMat{L, buf.as<uint8_t>()};
    };

    // 1. Main sweep: run_multi (FP32) across all types x {v4, ROW} x K in {2048,4096,5120,8192} x nt in {32..1024}
    const int64_t N_sweep = 256;
    const int max_nt = 1024;
    DevBuf wbuf, xbuf, xhbuf, xhtbuf, obuf_ref, obuf_fus, ohbuf_ref, ohbuf_fus;

    for (ggml_type type : types) {
        const auto * tr = ggml_get_type_traits(type);
        for (int64_t K : ks) {
            const auto raw = synth_weights(type, K, N_sweep, (uint32_t) (type * 10007 + K));
            std::vector<float> x_host((size_t) max_nt * K);
            std::vector<uint16_t> xh_host((size_t) max_nt * K);
            for (size_t i = 0; i < x_host.size(); ++i) {
                x_host[i] = nd(rng);
                xh_host[i] = f2h(x_host[i]);
            }
            xbuf.alloc(x_host.size() * 4);
            xhbuf.alloc(xh_host.size() * 2);
            G9_CK(hipMemcpy(xbuf.p, x_host.data(), xbuf.n, hipMemcpyHostToDevice));
            G9_CK(hipMemcpy(xhbuf.p, xh_host.data(), xhbuf.n, hipMemcpyHostToDevice));

            // Pre-decode 8 sampled rows on CPU for FP64 ground truth check.
            constexpr int SROWS = 8;
            std::vector<float> w_cpu((size_t) SROWS * K);
            const size_t rbytes = ggml_row_size(type, K);
            for (int sr = 0; sr < SROWS; ++sr) {
                const int64_t r = sr * (N_sweep - 1) / (SROWS - 1);
                tr->to_float(raw.data() + (size_t) r * rbytes, w_cpu.data() + (size_t) sr * K, K);
            }

            for (int is_row = 0; is_row < 2; ++is_row) {
                const V4Layout L = is_row ? row_layout(type, K, N_sweep) : v4_layout(type, K, N_sweep);
                const DevMat W = upload_mat(L, raw, wbuf);
                const DevMat * wp = &W;

                for (int nt : nts) {
                    ++total;
                    const size_t ne = (size_t) nt * N_sweep;
                    obuf_ref.alloc(ne * 4);
                    obuf_fus.alloc(ne * 4);
                    float * oref_p = obuf_ref.as<float>();
                    float * ofus_p = obuf_fus.as<float>();
                    gm_ref.run_multi(&wp, 1, xbuf.as<float>(), K, &oref_p, nt);
                    gm_fused.run_multi(&wp, 1, xbuf.as<float>(), K, &ofus_p, nt);
                    G9_CK(hipStreamSynchronize(st));
                    std::vector<float> href(ne), hfus(ne);
                    G9_CK(hipMemcpy(href.data(), obuf_ref.p, ne * 4, hipMemcpyDeviceToHost));
                    G9_CK(hipMemcpy(hfus.data(), obuf_fus.p, ne * 4, hipMemcpyDeviceToHost));

                    double max_abs = 0, cos_sim = 0, rel_l2 = 0;
                    bool finite = check_outputs(href.data(), hfus.data(), (int64_t) ne, max_abs, cos_sim, rel_l2);
                    double cpu_maxrel = 0;
                    for (int sr = 0; sr < SROWS; ++sr) {
                        const int64_t r = sr * (N_sweep - 1) / (SROWS - 1);
                        for (int c = 0; c < std::min(nt, 8); ++c) {
                            const int t = c * (nt - 1) / std::max(1, std::min(nt, 8) - 1);
                            double s = 0, sa = 0;
                            for (int64_t k = 0; k < K; ++k) {
                                const double p = (double) w_cpu[(size_t) sr * K + k] * (double) x_host[(size_t) t * K + k];
                                s += p; sa += fabs(p);
                            }
                            cpu_maxrel = std::max(cpu_maxrel, fabs((double) hfus[(size_t) t * N_sweep + r] - s) / (sa + 1e-30));
                        }
                    }
                    const bool ok = finite && cos_sim > 0.9995 && rel_l2 < 2.5e-2 && cpu_maxrel < 3e-3;
                    if (!ok) ++failed;
                    if (!ok || nt == 32 || nt == 1024) {
                        printf("fused[f32] %-5s %-3s K=%4lld N=%3lld nt=%4d: cos=%.6f relL2=%.2e cpu_err=%.2e %s\n",
                               ggml_type_name(type), is_row ? "ROW" : "v4 ", (long long) K, (long long) N_sweep, nt,
                               cos_sim, rel_l2, cpu_maxrel, ok ? "ok" : "FAIL");
                    }
                }

                // 2. run_multi_h (FP16 in/out, x_trans=false for all K; x_trans=true for K<=4096 where reference honors x_trans)
                for (int nt : {32, 64, 256, 1024}) {
                    const int max_xt = (K <= 4096) ? 2 : 1;
                    for (int xt = 0; xt < max_xt; ++xt) {
                        ++total;
                        const size_t ne = (size_t) nt * N_sweep;
                        ohbuf_ref.alloc(ne * 2);
                        ohbuf_fus.alloc(ne * 2);
                        const void * xin = xhbuf.p;
                        if (xt) {
                            xhtbuf.alloc((size_t) nt * K * 2);
                            h_trans(xhbuf.p, xhtbuf.p, nt, (int) K, st);
                            xin = xhtbuf.p;
                        }
                        gm_ref.run_multi_h(&wp, 1, xin, ohbuf_ref.p, nt, xt != 0);
                        gm_fused.run_multi_h(&wp, 1, xin, ohbuf_fus.p, nt, xt != 0);
                        G9_CK(hipStreamSynchronize(st));
                        std::vector<uint16_t> hhref(ne), hhfus(ne);
                        G9_CK(hipMemcpy(hhref.data(), ohbuf_ref.p, ne * 2, hipMemcpyDeviceToHost));
                        G9_CK(hipMemcpy(hhfus.data(), ohbuf_fus.p, ne * 2, hipMemcpyDeviceToHost));
                        std::vector<float> fref(ne), ffus(ne);
                        for (size_t i = 0; i < ne; ++i) { fref[i] = h2f(hhref[i]); ffus[i] = h2f(hhfus[i]); }
                        double max_abs = 0, cos_sim = 0, rel_l2 = 0;
                        bool finite = check_outputs(fref.data(), ffus.data(), (int64_t) ne, max_abs, cos_sim, rel_l2);
                        const bool ok = finite && cos_sim > 0.9995 && rel_l2 < 2.5e-2;
                        if (!ok) ++failed;
                        if (!ok || (nt == 256 && xt == max_xt - 1)) {
                            printf("fused[f16] %-5s %-3s K=%4lld N=%3lld nt=%4d xt=%d: cos=%.6f relL2=%.2e %s\n",
                                   ggml_type_name(type), is_row ? "ROW" : "v4 ", (long long) K, (long long) N_sweep, nt, xt,
                                   cos_sim, rel_l2, ok ? "ok" : "FAIL");
                        }
                    }
                }
            }
        }
    }

    // 3. Edge cases: odd N=260, odd Q6_K K=2304 (v4 tail superblock), non-contiguous ldx=K+3, stacked groups + begin() prefetch
    {
        // 3a. Q6_K K=2304 (odd superblock count: rem=1, W_tail=53), N=260 (non-64-multiple), ldx=K+3
        const int64_t K = 2304, N = 260, ldx = K + 3;
        const int nt = 100;
        const auto raw = synth_weights(GGML_TYPE_Q6_K, K, N, 777);
        std::vector<float> x_host((size_t) nt * ldx);
        for (auto & v : x_host) v = nd(rng);
        xbuf.alloc(x_host.size() * 4);
        G9_CK(hipMemcpy(xbuf.p, x_host.data(), xbuf.n, hipMemcpyHostToDevice));
        for (int is_row = 0; is_row < 2; ++is_row) {
            ++total;
            const V4Layout L = is_row ? row_layout(GGML_TYPE_Q6_K, K, N) : v4_layout(GGML_TYPE_Q6_K, K, N);
            const DevMat W = upload_mat(L, raw, wbuf);
            const DevMat * wp = &W;
            const size_t ne = (size_t) nt * N;
            obuf_ref.alloc(ne * 4); obuf_fus.alloc(ne * 4);
            float * oref_p = obuf_ref.as<float>(), * ofus_p = obuf_fus.as<float>();
            gm_ref.run_multi(&wp, 1, xbuf.as<float>(), ldx, &oref_p, nt);
            gm_fused.run_multi(&wp, 1, xbuf.as<float>(), ldx, &ofus_p, nt);
            G9_CK(hipStreamSynchronize(st));
            std::vector<float> href(ne), hfus(ne);
            G9_CK(hipMemcpy(href.data(), obuf_ref.p, ne * 4, hipMemcpyDeviceToHost));
            G9_CK(hipMemcpy(hfus.data(), obuf_fus.p, ne * 4, hipMemcpyDeviceToHost));
            double max_abs = 0, cos_sim = 0, rel_l2 = 0;
            bool finite = check_outputs(href.data(), hfus.data(), (int64_t) ne, max_abs, cos_sim, rel_l2);
            const bool ok = finite && cos_sim > 0.9995 && rel_l2 < 2.5e-2;
            if (!ok) ++failed;
            printf("fused[edge] Q6_K  %-3s K=%4lld N=%3lld nt=%4d ldx=%lld: cos=%.6f relL2=%.2e %s\n",
                   is_row ? "ROW" : "v4 ", (long long) K, (long long) N, nt, (long long) ldx, cos_sim, rel_l2, ok ? "ok" : "FAIL");
        }

        // 3b. Stacked group (nw=2) + begin()/prefetch() pipeline across 3 chunks (both run_multi and run_multi_h)
        const int64_t Kg = 4096, N0 = 128, N1 = 192;
        const int ntg = 96;
        const auto raw0 = synth_weights(GGML_TYPE_Q4_K, Kg, N0, 101);
        const auto raw1 = synth_weights(GGML_TYPE_Q4_K, Kg, N1, 202);
        DevBuf w0b, w1b, o0r, o1r, o0f, o1f;
        const DevMat W0 = upload_mat(v4_layout(GGML_TYPE_Q4_K, Kg, N0), raw0, w0b);
        const DevMat W1 = upload_mat(v4_layout(GGML_TYPE_Q4_K, Kg, N1), raw1, w1b);
        const DevMat * grp[2] = {&W0, &W1};
        std::vector<float> xg((size_t) ntg * Kg);
        std::vector<uint16_t> xhg((size_t) ntg * Kg);
        for (size_t i = 0; i < xg.size(); ++i) { xg[i] = nd(rng); xhg[i] = f2h(xg[i]); }
        xbuf.alloc(xg.size() * 4); xhbuf.alloc(xhg.size() * 2);
        G9_CK(hipMemcpy(xbuf.p, xg.data(), xbuf.n, hipMemcpyHostToDevice));
        G9_CK(hipMemcpy(xhbuf.p, xhg.data(), xhbuf.n, hipMemcpyHostToDevice));
        o0r.alloc((size_t) ntg * N0 * 4); o1r.alloc((size_t) ntg * N1 * 4);
        o0f.alloc((size_t) ntg * N0 * 4); o1f.alloc((size_t) ntg * N1 * 4);
        float * outr[2] = {o0r.as<float>(), o1r.as<float>()};
        float * outf[2] = {o0f.as<float>(), o1f.as<float>()};
        ohbuf_ref.alloc((size_t) ntg * (N0 + N1) * 2);
        ohbuf_fus.alloc((size_t) ntg * (N0 + N1) * 2);

        for (int chunk = 0; chunk < 3; ++chunk) {
            gm_ref.begin();
            gm_ref.run_multi(grp, 2, xbuf.as<float>(), Kg, outr, ntg);
            gm_ref.run_multi_h(grp, 2, xhbuf.p, ohbuf_ref.p, ntg, false);
            gm_fused.begin();
            gm_fused.run_multi(grp, 2, xbuf.as<float>(), Kg, outf, ntg);
            gm_fused.run_multi_h(grp, 2, xhbuf.p, ohbuf_fus.p, ntg, false);
        }
        G9_CK(hipStreamSynchronize(st));
        ++total;
        std::vector<float> r0((size_t) ntg * N0), f0((size_t) ntg * N0), r1((size_t) ntg * N1), f1((size_t) ntg * N1);
        G9_CK(hipMemcpy(r0.data(), o0r.p, o0r.n, hipMemcpyDeviceToHost));
        G9_CK(hipMemcpy(f0.data(), o0f.p, o0f.n, hipMemcpyDeviceToHost));
        G9_CK(hipMemcpy(r1.data(), o1r.p, o1r.n, hipMemcpyDeviceToHost));
        G9_CK(hipMemcpy(f1.data(), o1f.p, o1f.n, hipMemcpyDeviceToHost));
        double ma0, cs0, rl0, ma1, cs1, rl1;
        const bool ok_grp = check_outputs(r0.data(), f0.data(), (int64_t) r0.size(), ma0, cs0, rl0) &&
                            check_outputs(r1.data(), f1.data(), (int64_t) r1.size(), ma1, cs1, rl1) &&
                            cs0 > 0.9995 && rl0 < 2.5e-2 && cs1 > 0.9995 && rl1 < 2.5e-2;
        if (!ok_grp) ++failed;
        printf("fused[grp32] Q4_K v4  K=%4lld N=%lld+%lld nt=%d: cos=%.6f/%.6f relL2=%.2e/%.2e %s\n",
               (long long) Kg, (long long) N0, (long long) N1, ntg, cs0, cs1, rl0, rl1, ok_grp ? "ok" : "FAIL");

        ++total;
        const size_t neh = (size_t) ntg * (N0 + N1);
        std::vector<uint16_t> hhr(neh), hhf(neh);
        G9_CK(hipMemcpy(hhr.data(), ohbuf_ref.p, neh * 2, hipMemcpyDeviceToHost));
        G9_CK(hipMemcpy(hhf.data(), ohbuf_fus.p, neh * 2, hipMemcpyDeviceToHost));
        std::vector<float> fr(neh), ff(neh);
        for (size_t i = 0; i < neh; ++i) { fr[i] = h2f(hhr[i]); ff[i] = h2f(hhf[i]); }
        double mah, csh, rlh;
        const bool ok_grph = check_outputs(fr.data(), ff.data(), (int64_t) neh, mah, csh, rlh) && csh > 0.9995 && rlh < 2.5e-2;
        if (!ok_grph) ++failed;
        printf("fused[grp16] Q4_K v4  K=%4lld N=%lld+%lld nt=%d: cos=%.6f relL2=%.2e %s\n",
               (long long) Kg, (long long) N0, (long long) N1, ntg, csh, rlh, ok_grph ? "ok" : "FAIL");
    }

    G9_CK(hipStreamDestroy(st));
    printf("dqtest --fused: %d cases, %d failed -> %s\n", total, failed, failed ? "FAIL" : "PASS");
    return failed ? 2 : 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g9-dqtest MODEL.gguf [--multi] [--fused] | g9-dqtest --fused\n"); return 1; }
    bool run_fused = false;
    const char * model_path = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--multi")) mv_set_multi(true);
        else if (!strcmp(argv[i], "--fused")) run_fused = true;
        else if (!model_path) model_path = argv[i];
    }
    if (run_fused && !model_path) return run_fused_test();
    if (!model_path) { fprintf(stderr, "usage: g9-dqtest MODEL.gguf [--multi] [--fused] | g9-dqtest --fused\n"); return 1; }
    GGUFFile f; f.open(model_path);
    Weights w;
    w.load(f, [](const TensorInfo & t) { return t.n_dims >= 2 && t.name.find("ssm_conv1d") == std::string::npos; },
           [](const TensorInfo & t) { return t.n_dims < 2 || t.name == "token_embd.weight" || t.name == "output.weight" ||
                                             // G9_DQ_SKIP_BIG (16 GB cards): experts (not tested below) and the engram table stay off the GPU
                                             (getenv("G9_DQ_SKIP_BIG") && (t.ne[2] * t.ne[3] != 1 || t.name == "per_layer_token_embd.weight")); });
    hipStream_t st; G9_CK(hipStreamCreate(&st));
    Gemm gm(st);
    std::mt19937 rng(1);
    int bad_mats = 0, n_mats = 0;
    DevBuf a, b, xd, od;
    for (auto & t : f.tensors()) {
        const DevMat * M = w.find_mat(t.name);
        if (!M || t.ne[0] % 32 || t.ne[2] * t.ne[3] != 1 || !dq_supported(t.type)) continue;
        ++n_mats;
        const int64_t N = M->L.N, K = M->L.K;
        a.alloc((size_t) N * K * 2); b.alloc((size_t) N * K * 2);
        dq_f16(*M, 0, a.p, false, st);
        dq_f16(*M, 0, b.p, true, st);
        std::vector<uint16_t> ha((size_t) N * K), hb((size_t) N * K);
        G9_CK(hipMemcpyAsync(ha.data(), a.p, a.n, hipMemcpyDeviceToHost, st));
        G9_CK(hipMemcpyAsync(hb.data(), b.p, b.n, hipMemcpyDeviceToHost, st));
        G9_CK(hipStreamSynchronize(st));
        const auto * tr = ggml_get_type_traits(t.type);
        std::vector<float> ref(K);
        long mism = 0, tmis = 0;
        std::vector<int64_t> rows;
        for (int64_t r = 0; r < std::min<int64_t>(N, 64); ++r) rows.push_back(r);
        for (int i = 0; i < 64; ++i) rows.push_back(rng() % N);
        for (int64_t r = std::max<int64_t>(0, N - 64); r < N; ++r) rows.push_back(r);
        for (int64_t r : rows) {
            const uint8_t * src = f.data(t) + (size_t) r * t.row_bytes();
            if (t.type == GGML_TYPE_F32) memcpy(ref.data(), src, K * 4); else tr->to_float(src, ref.data(), K);
            for (int64_t k = 0; k < K; ++k) {
                const float g = h2f(ha[(size_t) r * K + k]), e = h2f(f2h(ref[k]));
                if (g != e && !(std::isnan(g) && std::isnan(e))) ++mism;
                if (memcmp(&ha[(size_t) r * K + k], &hb[(size_t) k * N + r], 2)) ++tmis;
            }
        }
        // int8 weights (prefill int8 path): sc * q (+ mn) must equal ggml's value on the sampled rows
        long i8mis = 0;
        if (dq8_supported(t.type) && K % 128 == 0) {
            const int64_t ns = K / 32;
            DevBuf q8w, q8s, q8m;
            q8w.alloc((size_t) N * K); q8s.alloc((size_t) N * ns * 2 * 4); q8m.alloc((size_t) N * (K / 16) * 4);
            G9_CK(hipMemset(q8m.p, 0, q8m.n));
            dq8(*M, (int8_t *) q8w.p, (float *) q8s.p, (float *) q8m.p, 2, st);
            std::vector<int8_t> hq((size_t) N * K); std::vector<float> hs((size_t) N * ns * 2), hm((size_t) N * (K / 16));
            G9_CK(hipStreamSynchronize(st));
            G9_CK(hipMemcpy(hq.data(), q8w.p, hq.size(), hipMemcpyDeviceToHost));
            G9_CK(hipMemcpy(hs.data(), q8s.p, hs.size() * 4, hipMemcpyDeviceToHost));
            G9_CK(hipMemcpy(hm.data(), q8m.p, hm.size() * 4, hipMemcpyDeviceToHost));
            for (int64_t r : rows) {
                const uint8_t * src = f.data(t) + (size_t) r * t.row_bytes();
                tr->to_float(src, ref.data(), K);
                for (int64_t k = 0; k < K; ++k) {
                    const float v = hs[(size_t) r * ns * 2 + k / 16] * (float) hq[(size_t) r * K + k] + hm[(size_t) r * (K / 16) + k / 16];
                    if (fabsf(v - ref[k]) > 1e-6f * fabsf(ref[k]) + 1e-30f) ++i8mis;
                }
            }
        }
        // GEMM: 16 random columns, rows sampled, vs a double dot of the fp16 values
        const int nt = 16;
        std::vector<float> x((size_t) nt * K);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto & v : x) v = nd(rng);
        xd.alloc(x.size() * 4); od.alloc((size_t) nt * N * 4);
        G9_CK(hipMemcpy(xd.p, x.data(), x.size() * 4, hipMemcpyHostToDevice));
        gm.run(*M, xd.as<float>(), K, od.as<float>(), N, nt);
        std::vector<float> o((size_t) nt * N);
        G9_CK(hipStreamSynchronize(st));
        G9_CK(hipMemcpy(o.data(), od.p, o.size() * 4, hipMemcpyDeviceToHost));
        double maxrel = 0;
        for (int i = 0; i < 64; ++i) {
            const int64_t r = rows[i * rows.size() / 64];
            for (int c = 0; c < nt; ++c) {
                double s = 0, sa = 0;
                for (int64_t k = 0; k < K; ++k) {
                    const double p = (double) h2f(ha[(size_t) r * K + k]) * h2f(f2h(x[(size_t) c * K + k]));
                    s += p; sa += fabs(p);
                }
                maxrel = std::max(maxrel, fabs(o[(size_t) c * N + r] - s) / (sa + 1e-30));
            }
        }
        static const double tol = getenv("G9_GEMM_I8") && !strcmp(getenv("G9_GEMM_I8"), "0") ? 2e-3 : 1.5e-2;   // int8 activations
        const bool ok = mism == 0 && tmis == 0 && i8mis == 0 && maxrel < tol;
        if (!ok) ++bad_mats;
        if (!ok || n_mats <= 12)
            printf("%-34s %-8s %6lld x %6lld %s: dq mismatches %ld, trans %ld, int8 %ld, gemm max err / sum|p| %.2e %s\n", t.name.c_str(),
                   ggml_type_name(t.type), (long long) N, (long long) K, M->L.row ? (M->L.r4 ? "R4 " : "ROW") : "v4 ", mism, tmis, i8mis, maxrel, ok ? "ok" : "FAIL");
    }
    printf("dqtest: %d matrices, %d failed -> %s\n", n_mats, bad_mats, bad_mats ? "FAIL" : "PASS");
    int rc = bad_mats ? 2 : 0;
    if (run_fused) {
        int frc = run_fused_test();
        if (frc != 0) rc = frc;
    }
    return rc;
}
