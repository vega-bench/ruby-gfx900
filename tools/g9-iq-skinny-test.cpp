// Candidate uses FP32 activations and dequantized weights. The baseline is
// the existing dequant-to-F16 + rocBLAS GEMM, timed including dequantization.
#include "device.h"
#include "gemm.h"
#include "gguf_file.h"
#include "repack.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

using namespace g9;

namespace {

constexpr std::array types = {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
                              GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0};
constexpr std::array widths = {1, 2, 4, 8, 16};
constexpr float padding = -12345.0f;
constexpr double unit_roundoff = std::numeric_limits<float>::epsilon() / 2.0;

struct Events {
    hipEvent_t start{}, end{};
    Events() {
        G9_CK(hipEventCreate(&start));
        G9_CK(hipEventCreate(&end));
    }
    ~Events() {
        (void) hipEventDestroy(end);
        (void) hipEventDestroy(start);
    }
};

template <class Run>
double time_us(hipStream_t st, const Events & events, Run run) {
    for (int i = 0; i < 3; ++i) run();
    G9_CK(hipEventRecord(events.start, st));
    constexpr int iterations = 15;
    for (int i = 0; i < iterations; ++i) run();
    G9_CK(hipEventRecord(events.end, st));
    G9_CK(hipEventSynchronize(events.end));
    float ms;
    G9_CK(hipEventElapsedTime(&ms, events.start, events.end));
    return ms * (1000.0 / iterations);
}

uint32_t ordered_float(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return bits & 0x80000000u ? 0x80000000u - (bits & 0x7fffffffu) : 0x80000000u + bits;
}

struct Error {
    double abs = 0, rel = 0, scaled = 0;
    uint32_t ulps = 0;
    bool pass = true;

    void measure(float actual, double ref, double dot_abs, double bound) {
        if (!std::isfinite(actual) || !std::isfinite(ref)) {
            pass = false;
            return;
        }
        const double error = std::abs(actual - ref);
        abs = std::max(abs, error);
        if (ref != 0) rel = std::max(rel, error / std::abs(ref));
        if (dot_abs != 0) scaled = std::max(scaled, error / dot_abs);
        const uint32_t a = ordered_float(actual), b = ordered_float((float) ref);
        ulps = std::max(ulps, a >= b ? a - b : b - a);
        pass &= error <= bound * dot_abs;
    }
};

const char * layout_name(const V4Layout & l) { return l.row ? (l.r4 ? "R4" : "ROW") : "v4"; }

bool run_case(const char * name, const V4Layout & layout, const uint8_t * raw, bool bench, bool all_widths,
              bool padded, Gemm & before, Gemm & after, hipStream_t st, const Events & events) {
    const int64_t k = layout.K, n = layout.N;
    const bool dp4a = getenv("G9_SKINNY_TEST_DP4A") && bench;
    const int64_t ldx = dp4a ? k : k + 3, ldo = n + (padded ? 5 : 0);
    constexpr std::array packed_widths = {1, 2, 4, 6, 8, 12, 16};
    const size_t raw_row = ggml_row_size(layout.type, k);
    DevBuf weights(layout.bytes);
    if (layout.row && !layout.r4) {
        G9_CK(hipMemcpy(weights.p, raw, layout.bytes, hipMemcpyHostToDevice));
    } else {
        std::vector<uint8_t> packed(layout.bytes);
        v4_pack(layout, raw, packed.data());
        G9_CK(hipMemcpy(weights.p, packed.data(), packed.size(), hipMemcpyHostToDevice));
    }
    const DevMat w{layout, weights.as<uint8_t>()};
    std::mt19937 rng(3001);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x(ldx * 17, padding);
    for (int m = 0; m < 17; ++m) {
        for (int64_t i = 0; i < k; ++i) x[m * ldx + i] = dist(rng);
    }
    std::vector<float> out(ldo * 17, padding);
    DevBuf xd(x.size() * sizeof(float)), od(out.size() * sizeof(float));
    G9_CK(hipMemcpy(xd.p, x.data(), xd.n, hipMemcpyHostToDevice));

    const int64_t rows = std::min<int64_t>(n, 256);
    DevBuf packed_x(dp4a ? 16 * q8_bytes(k) + 64 : 0);
    std::vector<float> qx(dp4a ? 16 * k : 0);
    std::vector<double> q_refs(dp4a ? rows * 16 : 0), q_magnitudes(q_refs.size());
    if (dp4a) {
        quantize_q8_1(xd.as<float>(), packed_x.p, k, 16, st);
        G9_CK(hipStreamSynchronize(st));
        std::vector<uint8_t> packed(16 * q8_bytes(k));
        G9_CK(hipMemcpy(packed.data(), packed_x.p, packed.size(), hipMemcpyDeviceToHost));
        for (size_t block = 0; block < qx.size() / QK8; ++block) {
            const uint8_t * bytes = packed.data() + block * Q8_BYTES;
            uint16_t scale;
            memcpy(&scale, bytes, sizeof(scale));
            for (int j = 0; j < QK8; ++j)
                qx[block * QK8 + j] = ggml_fp16_to_fp32(scale) * (int8_t) bytes[4 + j];
        }
    }
    std::vector<double> refs(rows * 16), magnitudes(rows * 16);
    std::vector<float> weights_fp32(k);
    const auto dequant = ggml_get_type_traits(layout.type)->to_float;
    const auto row = [&](int64_t sample) { return rows == 1 ? 0 : sample * (n - 1) / (rows - 1); };
    for (int64_t r = 0; r < rows; ++r) {
        dequant(raw + row(r) * raw_row, weights_fp32.data(), k);
        for (int m = 0; m < 16; ++m) {
            double ref = 0, magnitude = 0, q_ref = 0, q_magnitude = 0;
            for (int64_t i = 0; i < k; ++i) {
                const double term = (double) weights_fp32[i] * x[m * ldx + i];
                ref += term;
                magnitude += std::abs(term);
                if (dp4a) {
                    const double q_term = (double) weights_fp32[i] * qx[m * k + i];
                    q_ref += q_term;
                    q_magnitude += std::abs(q_term);
                }
            }
            refs[r * 16 + m] = ref;
            magnitudes[r * 16 + m] = magnitude;
            if (dp4a) {
                q_refs[r * 16 + m] = q_ref;
                q_magnitudes[r * 16 + m] = q_magnitude;
            }
        }
    }

    // Maximum serial FMA depth plus shuffle depth, two decoder roundings
    // and slack for the float-ordered CPU decoder. Near-zero relative
    // errors are reported separately and don't control acceptance.
    const int64_t lane_depth = layout.K % 256 == 0 || !layout.row ? 4 : 64;
    const int64_t fma_depth = 32 * ((k / 32 + lane_depth - 1) / lane_depth);
    const double rounding = (fma_depth + 8) * unit_roundoff;
    double bound = rounding / (1 - rounding);
#ifdef G9_GFX900
    const char * tile_env = getenv("G9_GEMM_SKINNY_TILE");
    const char * f16_env = getenv("G9_GEMM_SKINNY_F16");
    const bool skinny_f16 = layout.K % 256 == 0 && !layout.r4 && !layout.r11 &&
        (layout.type == GGML_TYPE_Q4_K || layout.type == GGML_TYPE_Q6_K || layout.type == GGML_TYPE_Q8_0) &&
        (!tile_env || strcmp(tile_env, "0") != 0) && (!f16_env || strcmp(f16_env, "0") != 0);
    if (skinny_f16) bound = std::max(bound, 3e-3);
#endif
    bool ok = true;
    for (int m = 1; m <= 16; ++m) {
        if (dp4a ? std::find(packed_widths.begin(), packed_widths.end(), m) == packed_widths.end()
                 : !all_widths && std::find(widths.begin(), widths.end(), m) == widths.end()) continue;
        std::fill(out.begin(), out.end(), padding);
        G9_CK(hipMemcpy(od.p, out.data(), od.n, hipMemcpyHostToDevice));
        auto candidate = [&] { after.run(w, xd.as<float>(), ldx, od.as<float>(), ldo, m); };
        auto baseline = [&] { before.run(w, xd.as<float>(), ldx, od.as<float>(), n, m); };
        candidate();
        G9_CK(hipStreamSynchronize(st));
        G9_CK(hipMemcpy(out.data(), od.p, od.n, hipMemcpyDeviceToHost));

        Error error;
        for (int64_t r = 0; r < rows; ++r) {
            for (int c = 0; c < m; ++c) {
                error.measure(out[c * ldo + row(r)], refs[r * 16 + c], magnitudes[r * 16 + c], bound);
            }
        }
        for (int c = 0; c < m; ++c) {
            for (int64_t r = 0; r < n; ++r) error.pass &= std::isfinite(out[c * ldo + r]) && out[c * ldo + r] != padding;
            for (int64_t r = n; r < ldo; ++r) error.pass &= out[c * ldo + r] == padding;
        }
        error.pass &= std::all_of(out.begin() + m * ldo, out.end(), [](float v) { return v == padding; });
        ok &= error.pass;
        double old_us = 0, new_us = 0;
        if (bench) {
            old_us = time_us(st, events, baseline);
            new_us = time_us(st, events, candidate);
        }
        if (dp4a) {
            auto matvec = [&] { mv_q8(w, 0, packed_x.p, k / QK8, od.as<float>(), ldo, m, st); };
            auto packed_run = [&] {
                quantize_q8_1(xd.as<float>(), packed_x.p, k, m, st);
                matvec();
            };
            const double packed_us = time_us(st, events, packed_run);
            const double kernel_us = time_us(st, events, matvec);
            G9_CK(hipMemcpy(out.data(), od.p, od.n, hipMemcpyDeviceToHost));
            Error packed_error;
            for (int64_t r = 0; r < rows; ++r) {
                for (int c = 0; c < m; ++c) {
                    const size_t i = r * 16 + c;
                    // Q8_1 also stores its sum at half precision, which affine dot kernels can use.
                    packed_error.measure(out[c * ldo + row(r)], q_refs[i], q_magnitudes[i], 1e-3);
                }
            }
            ok &= packed_error.pass;
            printf("dp4a,%s,%s,%s,%ld,%ld,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.9g,%s\n",
                   name, ggml_type_name(layout.type), layout_name(layout), k, n, m, old_us, new_us, packed_us,
                   kernel_us, layout.mat_bytes / (packed_us * 1000), layout.mat_bytes / (kernel_us * 1000),
                   packed_error.scaled, packed_error.pass ? "PASS" : "FAIL");
        }
        printf("%s,%s,%s,%ld,%ld,%d,%ld,%.9g,%.9g,%u,%.9g,%.9g,%.3f,%.3f,%.3f,%.3f,%s\n",
               name, ggml_type_name(layout.type), layout_name(layout), k, n, m, rows,
               error.abs, error.rel, error.ulps, error.scaled, bound, old_us, new_us,
               bench ? layout.mat_bytes / (old_us * 1000) : 0, bench ? layout.mat_bytes / (new_us * 1000) : 0,
               error.pass ? "PASS" : "FAIL");
    }
    if (!padded) {
        // M=17 must continue through the same GEMM on either handle.
        constexpr int m = 17;
        before.run(w, xd.as<float>(), ldx, od.as<float>(), n, m);
        G9_CK(hipStreamSynchronize(st));
        G9_CK(hipMemcpy(out.data(), od.p, od.n, hipMemcpyDeviceToHost));
        after.run(w, xd.as<float>(), ldx, od.as<float>(), n, m);
        G9_CK(hipStreamSynchronize(st));
        std::vector<float> fallback(out.size());
        G9_CK(hipMemcpy(fallback.data(), od.p, od.n, hipMemcpyDeviceToHost));
        const bool same = memcmp(out.data(), fallback.data(), od.n) == 0;
        printf("fallback,%s,%s,%s\n", name, layout_name(layout), same ? "PASS" : "FAIL");
        ok &= same;
    }
    return ok;
}

std::vector<uint8_t> synthetic(ggml_type type, int64_t k, int64_t n) {
    const size_t block_bytes = ggml_type_size(type);
    std::vector<uint8_t> raw(n * ggml_row_size(type, k));
    std::mt19937 rng(10);
    const auto scale = [&](size_t at) {
        const auto h = ggml_fp32_to_fp16((1 + rng() % 127) / 16384.0f);
        memcpy(raw.data() + at, &h, sizeof(h));
    };
    for (size_t at = 0; at < raw.size(); at += block_bytes) {
        for (size_t i = 0; i < block_bytes; ++i) raw[at + i] = (uint8_t) rng();
        if (type == GGML_TYPE_Q6_K) scale(at + block_bytes - 2);
        else {
            scale(at);
            if (type == GGML_TYPE_Q4_K) scale(at + 2);
        }
    }
    return raw;
}

// A group with only supported members takes the fused path. Adding an
// unsupported member must preserve the original group GEMM, including
// output splitting and a prefetch schedule across begin() calls.
bool test_groups(Gemm & before, Gemm & after, hipStream_t st) {
    constexpr int k = 256, m = 3, n0 = 9, n1 = 13;
    const auto raw0 = synthetic(GGML_TYPE_IQ3_XXS, k, n0);
    const auto raw1 = synthetic(GGML_TYPE_Q8_0, k, n1);
    std::vector<uint16_t> raw_half(k * n1, ggml_fp32_to_fp16(0.125f));
    DevBuf d0(raw0.size()), d1(raw1.size()), dh(raw_half.size() * sizeof(uint16_t));
    DevBuf xd(k * m * sizeof(float)), y0(n0 * m * sizeof(float)), y1(n1 * m * sizeof(float));
    G9_CK(hipMemcpy(d0.p, raw0.data(), d0.n, hipMemcpyHostToDevice));
    G9_CK(hipMemcpy(d1.p, raw1.data(), d1.n, hipMemcpyHostToDevice));
    G9_CK(hipMemcpy(dh.p, raw_half.data(), dh.n, hipMemcpyHostToDevice));
    std::array<float, k * m> x{};
    for (size_t i = 0; i < x.size(); ++i) x[i] = (int(i % 31) - 15) / 16.0f;
    G9_CK(hipMemcpy(xd.p, x.data(), xd.n, hipMemcpyHostToDevice));

    const DevMat w0{row_layout(GGML_TYPE_IQ3_XXS, k, n0), d0.as<uint8_t>()};
    const DevMat w1{row_layout(GGML_TYPE_Q8_0, k, n1), d1.as<uint8_t>()};
    const DevMat wh{row_layout(GGML_TYPE_F16, k, n1), dh.as<uint8_t>()};
    const DevMat * group[] = {&w0, &w1};
    float * outputs[] = {y0.as<float>(), y1.as<float>()};
    using Result = std::array<std::vector<float>, 2>;
    const auto get = [&] {
        Result result{std::vector<float>(n0 * m), std::vector<float>(n1 * m)};
        G9_CK(hipStreamSynchronize(st));
        G9_CK(hipMemcpy(result[0].data(), y0.p, y0.n, hipMemcpyDeviceToHost));
        G9_CK(hipMemcpy(result[1].data(), y1.p, y1.n, hipMemcpyDeviceToHost));
        return result;
    };

    after.run_multi(group, 2, xd.as<float>(), k, outputs, m);
    const auto fused_group = get();
    after.run(w0, xd.as<float>(), k, outputs[0], n0, m);
    after.run(w1, xd.as<float>(), k, outputs[1], n1, m);
    const bool fused_ok = fused_group == get();

    group[1] = &wh;
    before.run_multi(group, 2, xd.as<float>(), k, outputs, m);
    const auto fallback = get();
    bool fallback_ok = true;
    for (int chunk = 0; chunk < 2; ++chunk) {
        after.begin();
        after.run_multi(group, 2, xd.as<float>(), k, outputs, m);
        fallback_ok &= fallback == get();
    }
    printf("group,fused,%s\ngroup,mixed-fallback,%s\n", fused_ok ? "PASS" : "FAIL", fallback_ok ? "PASS" : "FAIL");
    return fused_ok && fallback_ok;
}

void audit(const GGUFFile & file) {
    std::map<ggml_type, int> count;
    for (const auto & t : file.tensors()) ++count[t.type];
    printf("file,%s,%s,%zu\n", file.path().c_str(), file.arch().c_str(), file.tensors().size());
    for (const auto & [type, n] : count) printf("type,%s,%d\n", ggml_type_name(type), n);
    std::set<std::tuple<ggml_type, int64_t, int64_t, int64_t>> seen;
    for (const auto & t : file.tensors()) {
        if (t.n_dims < 2 || !seen.emplace(t.type, t.ne[0], t.ne[1], t.nrows()).second) continue;
        printf("shape,%s,%s,%ld,%ld,%ld\n", t.name.c_str(), ggml_type_name(t.type), t.ne[0], t.ne[1], t.nrows());
    }
}

bool run_suite(int argc, char ** argv, hipStream_t st) {
    Events events;
    Gemm before(st), after(st);
    before.set_skinny(false);
    after.set_skinny(true, true);
    printf("case,type,layout,K,N,M,reference_rows,max_abs,max_rel,max_ulp,max_error_over_sum_abs,bound,"
           "baseline_us,fused_us,baseline_effective_GB_s,fused_effective_GB_s,result\n");
    bool ok = true;
    if (!getenv("G9_SKINNY_TEST_REAL_ONLY")) {
        ok = test_groups(before, after, st);
        for (auto type : types) {
            // Odd N covers v4 row-group tails. Odd block count covers v4 K tails.
            const int64_t k = 9 * ggml_blck_size(type), n = 67;
            const auto raw = synthetic(type, k, n);
            ok &= run_case("edge", row_layout(type, k, n), raw.data(), false, true, true, before, after, st, events);
            ok &= run_case("edge", v4_layout(type, k, n), raw.data(), false, true, true, before, after, st, events);
            if (r4_type(type)) ok &= run_case("edge", row4_layout(type, k, n), raw.data(), false, true, true, before, after, st, events);
        }
        constexpr std::array<std::array<int, 2>, 5> shapes = {{{4096, 4096}, {4096, 12288}, {12288, 4096}, {4096, 256}, {4096, 202048}}};
        for (const auto & [k, n] : shapes) {
            const auto raw = synthetic(GGML_TYPE_IQ3_XXS, k, n);
            ok &= run_case("muse-shape", row4_layout(GGML_TYPE_IQ3_XXS, k, n), raw.data(), true, false, false, before, after, st, events);
        }
    } else if (argc < 2) {
        throw std::runtime_error("real-only benchmark needs at least one GGUF file");
    }
    for (int arg = 1; arg < argc; ++arg) {
        GGUFFile file;
        file.open(argv[arg]);
        audit(file);
        std::set<std::tuple<ggml_type, int64_t, int64_t>> seen;
        const bool all_shapes = getenv("G9_SKINNY_TEST_ALL_SHAPES") && arg == 1;
        for (const auto & t : file.tensors()) {
            if (t.n_dims != 2 || t.ne[0] < 256 || t.ne[1] < 256) continue;
            const bool head = t.name == "output.weight";
            if (t.ne[1] > (all_shapes ? 32768 : 16384) && !head) continue;
            if (std::find(types.begin(), types.end(), t.type) == types.end()) continue;
            if (!head && !seen.emplace(t.type, all_shapes ? t.ne[0] : 0, all_shapes ? t.ne[1] : 0).second) continue;
            ok &= run_case(t.name.c_str(), pick_layout(t.type, t.ne[0], t.ne[1], 1), file.data(t),
                           true, false, false, before, after, st, events);
        }
    }
    printf("iq-skinny-test: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

} // namespace

int main(int argc, char ** argv) try {
    if (argc >= 2 && strcmp(argv[1], "--audit") == 0) {
        if (argc < 3) throw std::runtime_error("--audit needs at least one GGUF file");
        for (int i = 2; i < argc; ++i) {
            GGUFFile file;
            file.open(argv[i]);
            audit(file);
        }
        return 0;
    }
    // Make the pre-existing FP16 dequant + rocBLAS baseline explicit.
    const char * native = getenv("G9_SKINNY_TEST_I8");
    const bool use_int8 = native && strcmp(native, "1") == 0;
    if (setenv("G9_GEMM_I8", use_int8 ? "1" : "0", 1) != 0) {
        throw std::runtime_error("could not set baseline environment");
    }
    printf("control,%s\n", use_int8 ? "native Gemm" : "f16 dequant + rocBLAS");
    hipDeviceProp_t prop{};
    int device;
    G9_CK(hipGetDevice(&device));
    G9_CK(hipGetDeviceProperties(&prop, device));
    if ((std::strncmp(prop.gcnArchName, "gfx900", 6) != 0 && std::strncmp(prop.gcnArchName, "gfx906", 6) != 0) || prop.warpSize != 64) {
        throw std::runtime_error("test requires gfx900 or gfx906 with wave64");
    }
    printf("device,%s,%s,PCI %02x:%02x\n", prop.name, prop.gcnArchName, prop.pciBusID, prop.pciDeviceID);
    hipStream_t st;
    G9_CK(hipStreamCreate(&st));
    const bool ok = run_suite(argc, argv, st);
    G9_CK(hipStreamDestroy(st));
    return ok ? 0 : 2;
} catch (const std::exception & e) {
    fprintf(stderr, "iq-skinny-test: %s\n", e.what());
    return 1;
}
