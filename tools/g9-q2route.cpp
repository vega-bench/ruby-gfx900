// g9-q2route MODEL.gguf --expect-q2 N --arm row-tiled|row-untiled|v4  |  --synthetic [--arm ...]
//
// The Q2_0 prefill route, per tensor and in full, for BL-114.
//
// A file: every dense Q2_0 matrix Weights::load uploads, stated by name with the layout it was uploaded in and the arm
// dq_f16's guard (gemm.hip:358) selected for it. The arm MUST be the one --arm names, or the run fails: two runs that
// silently took the same path would otherwise both report a pass. Every element of every row is compared, in both
// orientations, bit for bit, against ggml's own CPU dequantiser (ggml_get_type_traits(Q2_0)->to_float, which is
// dequantize_row_q2_0 in ggml-quants.c: y = ((int)q - 1) * d in fp32, the same form the device body uses, so the
// product is exact on both sides and one fp16 rounding decides the word - including the sign of an exact zero).
// No sampling, no tolerance. A mismatch names its block (k / 64) and its sub-block inside that block ((k / 32) % 2),
// because what can go wrong for a 64-value type is which 18-byte block a sub-block sits in and which scale it reads.
//
// Non-finite policy, stated rather than discovered:
//   A real matrix   - a non-finite result on EITHER side is a failure. A trained file's Q2_0 scales are ordinary halves;
//                     an infinity or a NaN here means an overflow this comparison did not predict. Two non-finites are
//                     never accepted as "both bad": NaN against an infinity, or +inf against -inf, are different answers.
//   Synthetic bytes - every element has an expected class and sign computed here from the scale bits and the two-bit
//                     code by Q2_0's own rule, ((code - 1) * d). The product is exact in fp32 (|code - 1| <= 2 times a
//                     value that came from an fp16), so the fp16 rounding is one step and the expectation is exact: no
//                     approximation, no double rounding. Both the device's word and ggml's must match it, so a pair of
//                     identical wrong answers (NaN where an infinity belongs, +inf where -inf does) is a failure.
//                     A NaN whose payload differs between the two is counted and reported apart, and decides nothing:
//                     nothing here claims to define a NaN payload.
//
// Counts must be positive and are checked, not assumed: each matrix must compare exactly 2 * N * K elements, --expect-q2
// must parse as a whole non-negative integer and must equal the number of matrices actually compared (which must be > 0),
// a dense Q2_0 tensor that Weights::load did not upload fails its file instead of being noted, the layout must be Q2_0's
// own geometry (64 values in 18 bytes, a row stride equal to ggml's) or the matrix is refused, and one file per run.
#include "gguf_file.h"
#include "model.h"
#include "gemm.h"
#include "device.h"
#include "repack.h"
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cerrno>
#include <cinttypes>
#include <cstring>
#include <string>
#include <vector>

using namespace g9;

static uint16_t f2h(float x) { return ggml_fp32_to_fp16(x); }

// --- what one Q2_0 element must look like, from its own block's bits -------------------------------------------
struct Exp { bool nan, inf, neg; };
static Exp expect_q2(uint16_t hbits, int code) {
    const float d = ggml_fp16_to_fp32(hbits);
    const float v = (float) (code - 1) * d;            // exact in fp32: nothing here rounds, so nothing to reason about
    if (std::isnan(v)) return {true, false, std::signbit(v)};
    if (std::isinf(v)) return {false, true, std::signbit(v)};
    if (std::fabs(v) > 65504.0f) return {false, true, std::signbit(v)};   // past fp16's largest finite half -> signed inf
    return {false, false, std::signbit(v)};            // finite; an exact zero keeps the sign of the product
}

// Where an element lives in the ggml-order bytes of a row (rb bytes per row), and what its block says it must be.
static int code_at(const uint8_t * src, size_t rb, int64_t row, int64_t k) {
    const uint8_t * b = src + (size_t) row * rb + (size_t) (k / 64) * 18 + 2 + 8 * ((k / 32) % 2);
    return (int) ((b[k % 32 / 4] >> (2 * (k % 4))) & 3);
}
static uint16_t scale_at(const uint8_t * src, size_t rb, int64_t row, int64_t k) {
    const uint8_t * b = src + (size_t) row * rb + (size_t) (k / 64) * 18;
    return (uint16_t) (b[0] | ((uint16_t) b[1] << 8));
}

enum Mode { REAL, SYNTH };
struct Counters {
    long long els = 0, mism = 0, trans_mism = 0, nonfinite_real = 0, oracle_bad = 0, nf_pair = 0, nf_word = 0;
    bool failed() const { return mism || trans_mism || nonfinite_real || oracle_bad; }
    void add(const Counters & o) { els += o.els; mism += o.mism; trans_mism += o.trans_mism;
                                   nonfinite_real += o.nonfinite_real; oracle_bad += o.oracle_bad;
                                   nf_pair += o.nf_pair; nf_word += o.nf_word; }
};

// One side of a synthetic element against the rule. An infinity must be an infinity OF THE EXPECTED SIGN; a NaN only
// where a NaN belongs; a finite value must be nonzero unless zero belongs, and must carry the expected sign (an exact
// zero's sign is part of it: (-2) * 0 is -0, and the accepted kernel and ggml's reference both form that product).
static bool check_expect(Counters & c, const char * what, int64_t row, int64_t k, uint16_t sbits, int code,
                         const Exp & x, float v, const char * side) {
    const bool is_nan = std::isnan(v), is_inf = std::isinf(v);
    bool ok;
    if (x.nan) ok = is_nan;
    else if (x.inf) ok = is_inf && (std::signbit(v) == x.neg);
    else ok = !is_nan && !is_inf && (std::signbit(v) == x.neg);
    if (ok) return false;
    if (c.oracle_bad < 5)
        fprintf(stderr, "q2route: %s row %lld k %lld [block %lld sub %lld] scale 0x%04x code %d: %s gave %s, the rule says %s\n",
                what, (long long) row, (long long) k, (long long) (k / 64), (long long) ((k / 32) % 2), sbits, code, side,
                is_nan ? "NaN" : is_inf ? (std::signbit(v) ? "-inf" : "+inf")
                                        : (std::signbit(v) ? "a negative finite value" : "a non-negative finite value"),
                x.nan ? "NaN" : x.inf ? (x.neg ? "-inf" : "+inf")
                                      : (x.neg ? "a negative finite value" : "a non-negative finite value"));
    ++c.oracle_bad;
    return true;
}

// One element: the device's word against ggml's, and, for synthetic bytes, both against the rule above.
static void cmp_one(Counters & c, Mode md, const char * what, uint16_t got, float ref,
                    const uint8_t * src, size_t rb, int64_t row, int64_t k) {
    ++c.els;
    const uint16_t want = f2h(ref);
    const float g = ggml_fp16_to_fp32(got), e = ggml_fp16_to_fp32(want);
    const bool gn = !std::isfinite(g), en = !std::isfinite(e);

    if (md == REAL) {
        if (gn || en) {                                  // a real file's Q2_0 scale is never non-finite
            if (c.nonfinite_real < 5)
                fprintf(stderr, "q2route: %s row %lld k %lld: non-finite in a real matrix, device %g, ggml %g\n",
                        what, (long long) row, (long long) k, g, e);
            ++c.nonfinite_real;
            return;
        }
    } else {
        const uint16_t sbits = scale_at(src, rb, row, k);
        const int code = code_at(src, rb, row, k);
        const Exp x = expect_q2(sbits, code);
        if (check_expect(c, what, row, k, sbits, code, x, g, "the device")) return;
        if (check_expect(c, what, row, k, sbits, code, x, e, "ggml")) return;
        if (x.nan || x.inf) {                            // both sides are the expected class; the word is only reported
            ++c.nf_pair;
            if (got != want) ++c.nf_word;
            return;
        }
    }

    if (gn != en) {                                      // non-finite on one side only
        if (c.mism < 5)
            fprintf(stderr, "q2route: %s row %lld k %lld: non-finite on one side only, device %g, ggml %g\n",
                    what, (long long) row, (long long) k, g, e);
        ++c.mism;
        return;
    }
    if (gn && en) {                                      // both non-finite: the same class and sign was required above
        if (got != want) {                               // (a real matrix cannot reach this branch: it fails earlier)
            if (c.mism < 5)
                fprintf(stderr, "q2route: %s row %lld k %lld: same non-finite class, different words, device 0x%04x, ggml 0x%04x\n",
                        what, (long long) row, (long long) k, got, want);
            ++c.mism;
        }
        return;
    }
    if (got == want) return;
    if (c.mism < 5)
        fprintf(stderr, "q2route: %s row %lld k %lld [block %lld sub %lld]: device 0x%04x (%.9g), ggml 0x%04x (%.9g)\n",
                what, (long long) row, (long long) k, (long long) (k / 64), (long long) ((k / 32) % 2), got, g, want, e);
    ++c.mism;
}

// The arm dq_f16 will take for a Q2_0 matrix, from its layout and this process's environment (the guard at gemm.hip:358).
// r4 is never set for Q2_0 (row4_layout exists only for the IQ2/IQ3 types), and run_arm refuses a matrix that has it:
// an r4 row layout would take k_dqt<IQ3_XXS,true>, which is neither of the arms this tool names.
enum Arm { A_TILED, A_UNTILED, A_V4 };
static const char * arm_name(Arm a) { return a == A_TILED ? "row-tiled" : a == A_UNTILED ? "row-untiled" : "v4"; }
static Arm arm_of(const V4Layout & L) {
    if (!L.row) return A_V4;                                                        // not the ggml row bytes: k_dq only
    return (getenv("G9_DQ_UNTILED") == nullptr && L.K % 256 == 0) ? A_TILED : A_UNTILED;
}

// W through dq_f16 in both orientations, compared against the ggml-order bytes in src and against itself.
static bool run_arm(hipStream_t st, DevBuf & a, DevBuf & b, const DevMat & W, const uint8_t * src, size_t rb,
                    Mode md, const char * what, Counters & c) {
    const int64_t N = W.L.N, K = W.L.K;
    if (W.L.type != GGML_TYPE_Q2_0 || W.L.r4) {
        fprintf(stderr, "q2route: %s: the matrix is type %s r4 %d; this tool compares q2_0 row bytes only\n",
                what, ggml_type_name(W.L.type), W.L.r4);
        return false;
    }
    if (N <= 0 || K <= 0 || K % 64) {   // ggml's own dequantize_row_q2_0 asserts k % 64 == 0: refuse before it aborts
        fprintf(stderr, "q2route: %s: bad geometry N %lld K %lld (K must be a positive multiple of 64)\n",
                what, (long long) N, (long long) K);
        return false;
    }
    if (W.L.blck != 64 || W.L.bs != 18 || (size_t) (K / 64) * 18 != rb) {
        fprintf(stderr, "q2route: %s: the layout says %d values in %d bytes per block and %zu bytes a row; the comparison assumes 64 in 18 and %zu\n",
                what, W.L.blck, W.L.bs, rb, (size_t) (K / 64) * 18);
        return false;
    }
    a.alloc((size_t) N * K * 2);
    b.alloc((size_t) N * K * 2);
    dq_f16(W, 0, a.p, false, st);                        // k_dq, always: [N][K]
    dq_f16(W, 0, b.p, true, st);                         // the arm arm_of() names: [K][N], stride L.N (dq_f16's own default)
    std::vector<uint16_t> ha((size_t) N * K), hb((size_t) N * K);
    G9_CK(hipMemcpyAsync(ha.data(), a.p, a.n, hipMemcpyDeviceToHost, st));
    G9_CK(hipMemcpyAsync(hb.data(), b.p, b.n, hipMemcpyDeviceToHost, st));
    G9_CK(hipStreamSynchronize(st));

    const auto * tr = ggml_get_type_traits(GGML_TYPE_Q2_0);
    std::vector<float> ref(K);
    const long long before = c.els;
    for (int64_t r = 0; r < N; ++r) {
        tr->to_float(src + (size_t) r * rb, ref.data(), K);
        for (int64_t k = 0; k < K; ++k) {
            cmp_one(c, md, what, ha[(size_t) r * K + k], ref[k], src, rb, r, k);
            cmp_one(c, md, what, hb[(size_t) k * N + r], ref[k], src, rb, r, k);
            if (ha[(size_t) r * K + k] != hb[(size_t) k * N + r]) ++c.trans_mism;
        }
    }
    if (c.els - before != 2 * N * K || (c.els - before) <= 0) {
        fprintf(stderr, "q2route: %s: compared %lld elements, expected %lld\n",
                what, (long long) (c.els - before), (long long) (2 * N * K));
        return false;
    }
    printf("    %-72s %10lld elements, mismatches %lld, orientation %lld, non-finite in real %lld, against the rule %lld,"
           " non-finite pairs %lld (words differ %lld) -> %s\n",
           what, (long long) (c.els - before), c.mism, c.trans_mism, c.nonfinite_real, c.oracle_bad, c.nf_pair, c.nf_word,
           c.failed() ? "FAIL" : "ok");
    fflush(stdout);
    return true;
}

// --- synthetic Q2_0 bytes: scales and codes chosen here, not by a quantiser -------------------------------------
static const int QK2 = 64, BS2 = 18;   // ggml's Q2_0: one fp16 scale, then 16 bytes holding 64 two-bit codes

// Every class a half can be, and two NaN payloads, so a scale a quantiser would never emit is not skipped here.
// 16 entries. 0x0400 / 0x8400 are the smallest normal halves (+/-2^-14); 0x0001 / 0x8001 are the smallest subnormals
// (+/-2^-24); 0x7BFF / 0xFBFF are +/-65504, the largest finite halves, where code 11 (+/-2d) overflows to a signed inf.
static uint16_t synth_scale(int r, int bk) {
    static const uint16_t S[] = {
        0x3C00u, 0x4000u, 0x4400u, 0x7BFFu,        // +1, +2, +4, +65504 (so code 11, +2d, overflows to +inf)
        0x0000u, 0x8000u,                          // +0, -0
        0x0001u, 0x8001u,                          // +2^-24, -2^-24 (the smallest subnormal half, both signs)
        0x0400u, 0x8400u,                          // +2^-14, -2^-14 (the smallest normal half, both signs)
        0xC000u, 0xFBFFu,                          // -2, -65504 (so code 11, +2d, overflows to -inf)
        0x7C00u, 0xFC00u,                          // +inf, -inf
        0x7E00u, 0x7F00u                           // two quiet NaNs, different payloads
    };
    const int n = (int) (sizeof S / sizeof * S);
    return S[(size_t) ((r * 4 + bk) % n)];
}
static std::vector<uint8_t> synth_rows(int64_t K, int64_t N, int seed_rows) {
    std::vector<uint8_t> src((size_t) N * (K / QK2) * BS2);
    uint32_t rng = 0x9E3779B9u;
    for (int64_t r = 0; r < N; ++r) {
        for (int bk = 0; bk < K / QK2; ++bk) {
            uint8_t * p = src.data() + (size_t) (r * (K / QK2) + bk) * BS2;
            const uint16_t s = synth_scale((int) r, bk);
            p[0] = (uint8_t) (s & 0xFF);
            p[1] = (uint8_t) (s >> 8);
            for (int by = 0; by < 16; ++by) {
                uint8_t b = 0;
                for (int i = 0; i < 4; ++i) {
                    int code;
                    if (r < seed_rows) code = (by + (int) r + i) & 3;   // all four codes against every scale in turn
                    else { rng = rng * 1664525u + 1013904223u; code = (int) (rng >> 30); }
                    b |= (uint8_t) ((code & 3) << (2 * i));
                }
                p[2 + by] = b;
            }
        }
    }
    return src;
}
// Only the matrix --arm names is built and run: no call here can silently take the other path.
static bool synth_case(hipStream_t st, DevBuf & a, DevBuf & b, int64_t K, int64_t N, int seed_rows,
                       const char * tag, Arm want, Counters & tot) {
    const std::vector<uint8_t> src = synth_rows(K, N, seed_rows);
    const size_t rb = (size_t) (K / QK2) * BS2;
    char what[200];
    Counters c;
    DevBuf raw, vp;
    if (src.size() != (size_t) N * ggml_row_size(GGML_TYPE_Q2_0, K)) {
        fprintf(stderr, "q2route: %s: the bytes built are %zu, ggml says a q2_0 tensor of this shape holds %zu\n",
                tag, src.size(), (size_t) N * ggml_row_size(GGML_TYPE_Q2_0, K));
        return false;
    }
    if (want == A_V4) {
        const V4Layout vl = v4_layout(GGML_TYPE_Q2_0, K, N);
        std::vector<uint8_t> pk(vl.bytes);
        v4_pack(vl, src.data(), pk.data());
        vp.alloc(vl.bytes);
        G9_CK(hipMemcpy(vp.p, pk.data(), vl.bytes, hipMemcpyHostToDevice));
        DevMat M;
        M.L = vl;
        M.d = (const uint8_t *) vp.p;
        if (arm_of(vl) != A_V4) { fprintf(stderr, "q2route: %s v4: the guard takes %s\n", tag, arm_name(arm_of(vl))); return false; }
        snprintf(what, sizeof what, "%s v4 k_dq", tag);
        if (!run_arm(st, a, b, M, src.data(), rb, SYNTH, what, c)) return false;
    } else {
        const V4Layout rl = row_layout(GGML_TYPE_Q2_0, K, N);
        if (rl.row_bytes != rb || rl.bytes != src.size()) {
            fprintf(stderr, "q2route: %s: row_layout says %zu bytes a row and %zu total; the bytes built are %zu a row and %zu total\n",
                    tag, rl.row_bytes, rl.bytes, rb, src.size());
            return false;
        }
        raw.alloc(rl.bytes);
        G9_CK(hipMemcpy(raw.p, src.data(), src.size(), hipMemcpyHostToDevice));
        DevMat M;
        M.L = rl;
        M.d = (const uint8_t *) raw.p;
        if (arm_of(rl) != want) {
            fprintf(stderr, "q2route: %s ROW: the guard takes %s (K%%256=%lld, G9_DQ_UNTILED %s), --arm asked for %s\n",
                    tag, arm_name(arm_of(rl)), (long long) (K % 256), getenv("G9_DQ_UNTILED") ? "set" : "unset", arm_name(want));
            return false;
        }
        snprintf(what, sizeof what, "%s ROW %s", tag, arm_name(want));
        if (!run_arm(st, a, b, M, src.data(), rb, SYNTH, what, c)) return false;
    }
    tot.add(c);
    return true;
}

int main(int argc, char ** argv) {
    long long expect = -1;
    bool syn = false, have_arm = false;
    Arm want = A_TILED;
    std::vector<std::string> files;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--expect-q2") && i + 1 < argc) {
            char * end = nullptr;
            const char * s = argv[++i];
            errno = 0;
            const long long v = strtoll(s, &end, 10);
            if (errno || end == s || (end && *end) || v < 0) {
                fprintf(stderr, "q2route: --expect-q2 needs a whole non-negative integer, got '%s'\n", s);
                return 1;
            }
            expect = v;
            continue;
        }
        if (!strcmp(argv[i], "--arm") && i + 1 < argc) {
            const char * s = argv[++i];
            if (!strcmp(s, "row-tiled")) want = A_TILED;
            else if (!strcmp(s, "row-untiled")) want = A_UNTILED;
            else if (!strcmp(s, "v4")) want = A_V4;
            else { fprintf(stderr, "q2route: --arm takes row-tiled, row-untiled or v4, got '%s'\n", s); return 1; }
            have_arm = true;
            continue;
        }
        if (!strcmp(argv[i], "--synthetic")) { syn = true; continue; }
        if (argv[i][0] == '-') { fprintf(stderr, "q2route: unknown option %s\n", argv[i]); return 1; }
        files.push_back(argv[i]);
    }
    if (files.size() > 1) { fprintf(stderr, "q2route: one file per run, so --expect-q2 and --arm name that run\n"); return 1; }
    if (!files.empty() && (!have_arm || expect < 0)) {
        fprintf(stderr, "q2route: a file run needs --expect-q2 N and --arm row-tiled|row-untiled|v4\n");
        return 1;
    }
    if (files.empty() && !syn) {
        fprintf(stderr, "usage: g9-q2route MODEL.gguf --expect-q2 N --arm row-tiled|row-untiled|v4 | --synthetic [--arm ...]\n");
        return 1;
    }

    hipStream_t st;
    G9_CK(hipStreamCreate(&st));
    DevBuf a, b;
    Counters tot;
    int bad = 0;
    long long n_cases_ok = 0, n_mats_total = 0;

    if (syn) {
        const Arm wa = have_arm ? want : A_TILED;
        printf("== synthetic Q2_0 bytes: scales and codes chosen here, not by a quantiser (--arm %s, G9_DQ_UNTILED %s)\n",
               arm_name(wa), getenv("G9_DQ_UNTILED") ? "set" : "unset");
        Counters s;
        bool ok = true;
        ok = synth_case(st, a, b, 256, 8, 5, "K256xN8 one tile = 4 blocks, 4 distinct scales a row", wa, s) && ok;
        ok = synth_case(st, a, b, 512, 4, 3, "K512xN4 two tiles, block index continues across them", wa, s) && ok;
        ok = synth_case(st, a, b, 2048, 16, 14, "K2048xN16 every scale in the table, all four codes", wa, s) && ok;
        if (wa == A_UNTILED)   // one block a row is not a multiple of 256, so only the untiled arm can reach it
            ok = synth_case(st, a, b, 64, 3, 3, "K64xN3 one block a row", wa, s) && ok;
        const bool pass = ok && !s.failed() && s.els > 0;
        printf("  synthetic: %lld elements, mismatches %lld, orientation %lld, non-finite in real %lld, against the rule %lld,"
               " non-finite pairs %lld (words differ %lld) -> %s\n",
               s.els, s.mism, s.trans_mism, s.nonfinite_real, s.oracle_bad, s.nf_pair, s.nf_word, pass ? "PASS" : "FAIL");
        if (!pass) ++bad; else ++n_cases_ok;
        tot.add(s);
    }

    for (const std::string & path : files) {
        GGUFFile f;
        f.open(path);
        Weights w;
        w.load(f, [](const TensorInfo & t) { return t.n_dims >= 2 && t.name.find("ssm_conv1d") == std::string::npos; },
               [](const TensorInfo & t) { return t.n_dims < 2 || t.name == "token_embd.weight" || t.name == "output.weight"; });
        long long n_mats = 0, n_expert = 0;
        Counters ft;
        printf("== %s  (--arm %s, --expect-q2 %lld, G9_DQ_UNTILED %s)\n", f.path().c_str(), arm_name(want), expect,
               getenv("G9_DQ_UNTILED") ? "set" : "unset");
        for (const TensorInfo & t : f.tensors()) {
            if (t.type != GGML_TYPE_Q2_0) continue;
            if (t.ne[2] * t.ne[3] != 1) {
                printf("  %-40s q2_0, %lld experts: not a dense prefill matrix, not compared\n",
                       t.name.c_str(), (long long) (t.ne[2] * t.ne[3]));
                ++n_expert;
                continue;
            }
            const DevMat * M = w.find_mat(t.name);
            if (!M) {
                fprintf(stderr, "q2route: %s is a dense q2_0 matrix that Weights::load did not upload\n", t.name.c_str());
                ++bad;
                continue;
            }
            if (t.ne[0] % 64) {
                fprintf(stderr, "q2route: %s has K %lld, not a multiple of 64: ggml's own q2_0 to_float asserts k %% 64 == 0, so this matrix cannot be compared\n",
                        t.name.c_str(), (long long) t.ne[0]);
                ++bad;
                continue;
            }
            const int64_t N = M->L.N, K = M->L.K;
            if (M->L.row && M->L.row_bytes != t.row_bytes()) {   // the kernels read with L.row_bytes as the row stride
                fprintf(stderr, "q2route: %s: the layout's row stride is %zu, ggml's is %zu: the comparison would read different bytes than the kernel\n",
                        t.name.c_str(), M->L.row_bytes, t.row_bytes());
                ++bad;
                continue;
            }
            if (arm_of(M->L) != want) {
                fprintf(stderr, "q2route: %s: the guard takes %s (row=%d r4=%d K%%256=%lld, G9_DQ_UNTILED %s) but --arm asked for %s\n",
                        t.name.c_str(), arm_name(arm_of(M->L)), (int) M->L.row, (int) M->L.r4, (long long) (K % 256),
                        getenv("G9_DQ_UNTILED") ? "set" : "unset", arm_name(want));
                ++bad;
                continue;
            }
            ++n_mats;
            char what[220];
            snprintf(what, sizeof what, "%-40s %6lld x %6lld %-3s %-11s [%lld blocks a row]", t.name.c_str(),
                     (long long) N, (long long) K, M->L.row ? (M->L.r4 ? "R4" : "ROW") : "v4", arm_name(want),
                     (long long) (K / 64));
            Counters c;
            if (!run_arm(st, a, b, *M, f.data(t), t.row_bytes(), REAL, what, c)) { ++bad; continue; }
            ft.add(c);
        }
        const bool ok = !ft.failed() && n_mats > 0 && n_mats == expect;
        printf("  %s: %lld dense Q2_0 matrices compared (--expect-q2 %lld), %lld expert tensors not compared, %lld elements,"
               " mismatches %lld, orientation %lld, non-finite in real %lld, against the rule %lld, non-finite pairs %lld"
               " (words differ %lld) -> %s\n",
               ok ? "PASS" : "FAIL", n_mats, expect, n_expert, ft.els, ft.mism, ft.trans_mism, ft.nonfinite_real,
               ft.oracle_bad, ft.nf_pair, ft.nf_word, ok ? "PASS" : "FAIL");
        fflush(stdout);
        if (!ok) ++bad;
        else ++n_cases_ok;
        n_mats_total += n_mats;
        tot.add(ft);
    }

    const bool all = !bad && !tot.failed() && tot.els > 0 && n_cases_ok > 0;
    printf("q2route: %lld elements over %lld matrix comparisons and %ld case(s) passed, mismatches %lld, orientation %lld,"
           " non-finite in real %lld, against the rule %lld, non-finite pairs %lld (words differ %lld), failed cases %d -> %s\n",
           tot.els, n_mats_total, (long) n_cases_ok, tot.mism, tot.trans_mism, tot.nonfinite_real, tot.oracle_bad,
           tot.nf_pair, tot.nf_word, bad, all ? "PASS" : "FAIL");
    return all ? 0 : 2;
}
