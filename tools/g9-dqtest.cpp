// g9-dqtest MODEL.gguf: the prefill GEMM path against ggml's CPU dequantisers (ruby). For every matrix: dq_f16 rows
// (both orientations) vs to_float -> fp16 on sampled rows; then Gemm::run on 16 random columns vs a CPU dot product
// of the same fp16 values. Layout from G9_LAYOUT / G9_R4 as in the engine.
#include "gguf_file.h"
#include "model.h"
#include "gemm.h"
#include "device.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

using namespace g9;

static float h2f(uint16_t h) { return ggml_fp16_to_fp32(h); }
static uint16_t f2h(float x) { return ggml_fp32_to_fp16(x); }

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g9-dqtest MODEL.gguf [--multi]\n"); return 1; }
    for (int i = 2; i < argc; ++i) if (!strcmp(argv[i], "--multi")) mv_set_multi(true);
    GGUFFile f; f.open(argv[1]);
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
    return bad_mats ? 2 : 0;
}
