// Standalone C++17 host unit test for Wave 24/26 Track D:
//   NemoChonk-95B "Warp-Drive" Cold Decode — Bit-Exact Expert-Grouped verify_n (G9_NEMO_VER_GRP=1),
//   Device-Side HIP-Graphed Fixed-Grid verify_n (G9_NEMO_VER_GRAPH=1), Compound HBM2-MTP3 (G9_NEMO_HBM_MTP=1),
//   Adaptive HBM_DRAFT_K Controller (G9_NEMO_HBM_ADAPT=1), and Persistent Zero-Copy Oracle Prefetch Pool.
//
// Build & run on macOS/Linux (no ROCm required):
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror tests/test_nemo_warp.cpp -o /tmp/test_nemo_warp && /tmp/test_nemo_warp
//   clang++ -std=c++17 -O2 -g -fsanitize=address,undefined -Wall -Wextra -Werror tests/test_nemo_warp.cpp -o /tmp/test_nemo_warp_asan && /tmp/test_nemo_warp_asan

#define G9_NEMO_HOST_ONLY
#include "../src/core/exp_cache_plan.h"
#include "../src/models/nemochonk/nemochonk.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

static int g_fail = 0;

static void check(bool ok, const std::string & what) {
    printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    fflush(stdout);
    g_fail += !ok;
}

// ---- Exact IEEE-754 binary16 & MXFP4 arithmetic matching gfx900 pk_vperm kernels ----

static inline uint32_t f2u(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}
static inline float u2f(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_f16(float f) {
    const uint32_t u = f2u(f);
    const uint32_t sg = (u >> 16) & 0x8000u;
    const uint32_t a = u & 0x7fffffffu;
    if (a >= 0x7f800000u) return (uint16_t) (sg | (a > 0x7f800000u ? 0x7e00u : 0x7c00u));
    if (a >= 0x477ff000u) return (uint16_t) (sg | 0x7c00u);
    if (a < 0x38800000u) return (uint16_t) (sg | (uint32_t) std::rintf(u2f(a) * 16777216.0f));
    const uint32_t m = a - 0x38000000u;
    return (uint16_t) (sg | ((m + 0x0fffu + ((m >> 13) & 1u)) >> 13));
}

static inline float f16_to_f32(uint16_t h) {
    const uint32_t sg = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 31u;
    const uint32_t m = h & 0x3ffu;
    if (e == 0) return u2f(sg | f2u((float) m * (1.0f / 16777216.0f)));
    return u2f(sg | (e == 31 ? 0x7f800000u : (e + 112u) << 23) | (m << 13));
}

// Emulates v_pk_fma_f16 (lane-wise FP16 FMA rounded to binary16)
static inline uint16_t fma_f16(uint16_t a, uint16_t b, uint16_t c) {
    return f32_to_f16(std::fmaf(f16_to_f32(a), f16_to_f32(b), f16_to_f32(c)));
}
static inline uint16_t add_f16(uint16_t a, uint16_t b) {
    return f32_to_f16(f16_to_f32(a) + f16_to_f32(b));
}

// MXFP4 e2m1 lookup table (exact 4-bit nibble -> float)
static constexpr float E2M1_LUT[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline float e8m0_to_f32(uint8_t e) {
    if (e == 0) return u2f(0x00400000u);   // 2^-127
    return u2f((uint32_t) e << 23);
}

static inline float clamp_relu_sqr(float x, float clamp_c, float inv_clamp) {
    if (x <= 0.0f) return 0.0f;
    const float v = (clamp_c > 0.0f) ? (clamp_c * std::tanh(x * inv_clamp)) : x;
    return v * v;
}

// Mirrors mx4_dot32 / mx4_dot32_cols on 32 e2m1 weights and 32 FP16 activations
struct Mx4Blk32 {
    uint8_t nib[32];   // 0..15 e2m1 codes
    uint8_t e8m0;      // block exponent
};

static float mx4_dot32_host(const Mx4Blk32 & blk, const uint16_t * xh) {
    // Mirrors mx4_dot32 & mx4_dot32_cols exact lane pairing:
    //   h0 accumulates low nibbles (0..15) in pairs (2i, 2i+1);
    //   h1 accumulates high nibbles (16..31) in pairs (16+2i, 16+2i+1);
    //   hs = hadd2(h0, h1); return low2float(hs) + high2float(hs).
    uint16_t h0_lo = 0, h0_hi = 0, h1_lo = 0, h1_hi = 0;
    for (int p = 0; p < 8; ++p) {
        const uint16_t w0l = f32_to_f16(E2M1_LUT[blk.nib[2 * p + 0] & 15u]);
        const uint16_t w0h = f32_to_f16(E2M1_LUT[blk.nib[2 * p + 1] & 15u]);
        const uint16_t w1l = f32_to_f16(E2M1_LUT[blk.nib[16 + 2 * p + 0] & 15u]);
        const uint16_t w1h = f32_to_f16(E2M1_LUT[blk.nib[16 + 2 * p + 1] & 15u]);
        if (p == 0) {
            h0_lo = fma_f16(w0l, xh[2 * p + 0], 0);
            h0_hi = fma_f16(w0h, xh[2 * p + 1], 0);
            h1_lo = fma_f16(w1l, xh[16 + 2 * p + 0], 0);
            h1_hi = fma_f16(w1h, xh[16 + 2 * p + 1], 0);
        } else {
            h0_lo = fma_f16(w0l, xh[2 * p + 0], h0_lo);
            h0_hi = fma_f16(w0h, xh[2 * p + 1], h0_hi);
            h1_lo = fma_f16(w1l, xh[16 + 2 * p + 0], h1_lo);
            h1_hi = fma_f16(w1h, xh[16 + 2 * p + 1], h1_hi);
        }
    }
    const uint16_t hs_lo = add_f16(h0_lo, h1_lo);
    const uint16_t hs_hi = add_f16(h0_hi, h1_hi);
    return f16_to_f32(hs_lo) + f16_to_f32(hs_hi);
}

// ---- Suite 1: Bit-exact expert-grouped verify_n emulation ----

constexpr int NEMO_GRP = 8;

struct HostExpGrp {
    int eid = -1;
    int cnt = 0;
    int tok[NEMO_GRP] = {};
    int item[NEMO_GRP] = {};
};

struct GroupResult {
    std::vector<HostExpGrp> grps;
    std::vector<int> exp_cnt;
    uint64_t active_items = 0;
    uint64_t total_groups = 0;
    uint64_t oracle_hits = 0;
};

// Mirrors k_nemo_moe_group_ver (with optional shuffled item arrival order simulating GPU atomicAdd scheduling!)
static GroupResult run_moe_group_ver(const std::vector<int> & ids, int topk, int n_exp,
                                     const std::vector<uint8_t> * is_oracle, std::mt19937 * shuffle_rng = nullptr) {
    const int nz = (int) ids.size();
    GroupResult res;
    res.exp_cnt.assign((size_t) n_exp, 0);
    for (int i = 0; i < nz; ++i) {
        const int e = ids[(size_t) i];
        if (e >= 0 && e < n_exp) ++res.exp_cnt[(size_t) e];
    }

    std::vector<int> grp_off((size_t) n_exp, 0);
    int total_g = 0;
    uint64_t total_i = 0;
    for (int e = 0; e < n_exp; ++e) {
        const int c = res.exp_cnt[(size_t) e];
        grp_off[(size_t) e] = total_g;
        const int ng = (c + NEMO_GRP - 1) / NEMO_GRP;
        total_g += ng;
        total_i += (uint64_t) c;
        if (is_oracle && c > 0 && (*is_oracle)[(size_t) e]) res.oracle_hits += (uint64_t) c;
    }
    res.active_items = total_i;
    res.total_groups = (uint64_t) total_g;
    res.grps.resize((size_t) total_g);

    for (int e = 0; e < n_exp; ++e) {
        const int c = res.exp_cnt[(size_t) e];
        const int ng = (c + NEMO_GRP - 1) / NEMO_GRP;
        for (int k = 0; k < ng; ++k) {
            HostExpGrp & g = res.grps[(size_t) (grp_off[(size_t) e] + k)];
            g.eid = e;
            g.cnt = std::min(NEMO_GRP, c - k * NEMO_GRP);
        }
    }

    // Build item visitation order (optionally randomly permuted to model non-deterministic GPU atomicAdd order!)
    std::vector<int> order((size_t) nz);
    std::iota(order.begin(), order.end(), 0);
    if (shuffle_rng) std::shuffle(order.begin(), order.end(), *shuffle_rng);

    std::vector<int> pos((size_t) n_exp, 0);
    for (int item : order) {
        const int e = ids[(size_t) item];
        if (e < 0 || e >= n_exp) continue;
        const int p = pos[(size_t) e]++;
        HostExpGrp & g = res.grps[(size_t) (grp_off[(size_t) e] + (p >> 3))];
        const int slot = p & 7;
        g.tok[slot] = item / topk;
        g.item[slot] = item;
    }
    return res;
}

// Synthetic MXFP4 expert weights: [n_exp][rows][nsb * 4] blocks of 32
struct SyntheticExpWeights {
    int n_exp = 0;
    int K = 0;
    int N = 0;
    int nsb = 0;
    std::vector<Mx4Blk32> blks;   // [e][row][sb * 4 + b]

    void init(int ne, int k, int n, uint32_t seed) {
        n_exp = ne; K = k; N = n; nsb = k / 128;
        blks.resize((size_t) ne * (size_t) n * (size_t) nsb * 4);
        std::mt19937 rng(seed);
        for (auto & blk : blks) {
            // Exponents around 2^-5 .. 2^-2 (typical scaled weights)
            blk.e8m0 = (uint8_t) (122 + (rng() % 5u));
            for (int i = 0; i < 32; ++i) blk.nib[i] = (uint8_t) (rng() & 15u);
        }
    }
    const Mx4Blk32 & at(int e, int row, int sb, int b) const {
        return blks[(((size_t) e * (size_t) N + (size_t) row) * (size_t) nsb + (size_t) sb) * 4 + (size_t) b];
    }
};

// Reference ungrouped k_nemo_mxfp4_up_act (4 waves, sb=0..nsb-1, wave handles block w)
static void ref_up_act(const SyntheticExpWeights & W, const std::vector<int> & ids,
                       const std::vector<float> & lat, std::vector<float> & out_h,
                       int T, int ku, float clamp_c) {
    const int K = W.K, N = W.N, nsb = W.nsb;
    const float inv_c = clamp_c > 0.0f ? (1.0f / clamp_c) : 0.0f;
    out_h.assign((size_t) T * ku * N, -777.0f);   // poison skipped slots
    std::vector<uint16_t> xs((size_t) K);
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < K; ++i) xs[(size_t) i] = f32_to_f16(lat[(size_t) t * K + i]);
        for (int s = 0; s < ku; ++s) {
            const int z = t * ku + s;
            const int eid = ids[(size_t) z];
            if (eid < 0) continue;
            for (int row = 0; row < N; ++row) {
                float red[4] = {};
                for (int w = 0; w < 4; ++w) {
                    float acc = 0.0f;
                    for (int sb = 0; sb < nsb; ++sb) {
                        const Mx4Blk32 & blk = W.at(eid, row, sb, w);
                        acc = std::fmaf(e8m0_to_f32(blk.e8m0), mx4_dot32_host(blk, &xs[(size_t) (sb * 4 + w) * 32]), acc);
                    }
                    red[w] = acc;
                }
                const float sum = (red[0] + red[1]) + (red[2] + red[3]);
                out_h[(size_t) z * N + row] = clamp_relu_sqr(sum, clamp_c, inv_c);
            }
        }
    }
}

// Grouped k_nemo_mxfp4_up_ver_grp (4 waves, identical schedule)
static void grp_up_ver(const SyntheticExpWeights & W, const std::vector<HostExpGrp> & grps,
                       const std::vector<float> & lat, std::vector<float> & out_h,
                       int T, int ku, float clamp_c) {
    const int K = W.K, N = W.N, nsb = W.nsb;
    const float inv_c = clamp_c > 0.0f ? (1.0f / clamp_c) : 0.0f;
    out_h.assign((size_t) T * ku * N, -777.0f);
    std::vector<uint16_t> xs((size_t) NEMO_GRP * K);
    for (const HostExpGrp & g : grps) {
        if (g.eid < 0) continue;
        for (int c = 0; c < g.cnt; ++c) {
            for (int i = 0; i < K; ++i)
                xs[(size_t) c * K + i] = f32_to_f16(lat[(size_t) g.tok[c] * K + i]);
        }
        for (int row = 0; row < N; ++row) {
            float red[NEMO_GRP][4] = {};
            for (int w = 0; w < 4; ++w) {
                float acc[NEMO_GRP] = {};
                for (int sb = 0; sb < nsb; ++sb) {
                    const Mx4Blk32 & blk = W.at(g.eid, row, sb, w);
                    const float sc = e8m0_to_f32(blk.e8m0);
                    for (int c = 0; c < g.cnt; ++c) {
                        acc[c] = std::fmaf(sc, mx4_dot32_host(blk, &xs[(size_t) c * K + (size_t) (sb * 4 + w) * 32]), acc[c]);
                    }
                }
                for (int c = 0; c < g.cnt; ++c) red[c][w] = acc[c];
            }
            for (int c = 0; c < g.cnt; ++c) {
                const float sum = (red[c][0] + red[c][1]) + (red[c][2] + red[c][3]);
                out_h[(size_t) g.item[c] * N + row] = clamp_relu_sqr(sum, clamp_c, inv_c);
            }
        }
    }
}

// Reference ungrouped k_nemo_mxfp4_down_w<WAVES>
template <int WAVES>
static void ref_down_w(const SyntheticExpWeights & W, const std::vector<int> & ids,
                       const std::vector<float> & wts, const std::vector<float> & h,
                       std::vector<float> & out_part, int T, int ku) {
    const int K = W.K, N = W.N, nsb = W.nsb;
    out_part.assign((size_t) T * ku * N, 12345.678f);   // pre-fill with stale garbage to verify every slot is written!
    std::vector<uint16_t> xs((size_t) K);
    for (int z = 0; z < T * ku; ++z) {
        const int eid = ids[(size_t) z];
        if (eid < 0) {
            for (int row = 0; row < N; ++row) out_part[(size_t) z * N + row] = 0.0f;
            continue;
        }
        for (int i = 0; i < K; ++i) xs[(size_t) i] = f32_to_f16(h[(size_t) z * K + i]);
        for (int row = 0; row < N; ++row) {
            float red[WAVES] = {};
            for (int w = 0; w < WAVES; ++w) {
                float acc = 0.0f;
                for (int sb = w; sb < nsb; sb += WAVES) {
                    for (int b = 0; b < 4; ++b) {
                        const Mx4Blk32 & blk = W.at(eid, row, sb, b);
                        acc = std::fmaf(e8m0_to_f32(blk.e8m0), mx4_dot32_host(blk, &xs[(size_t) (sb * 4 + b) * 32]), acc);
                    }
                }
                red[w] = acc;
            }
            float s = (red[0] + red[1]) + (red[2] + red[3]);
            if constexpr (WAVES == 8) s += (red[4] + red[5]) + (red[6] + red[7]);
            out_part[(size_t) z * N + row] = s * wts[(size_t) z];
        }
    }
}

// Grouped k_nemo_zero_pruned_part + k_nemo_mxfp4_down_ver_grp<WAVES>
template <int WAVES>
static void grp_down_ver(const SyntheticExpWeights & W, const std::vector<int> & ids,
                         const std::vector<HostExpGrp> & grps,
                         const std::vector<float> & wts, const std::vector<float> & h,
                         std::vector<float> & out_part, int T, int ku, bool has_pruned) {
    const int K = W.K, N = W.N, nsb = W.nsb;
    out_part.assign((size_t) T * ku * N, 12345.678f);   // pre-fill with stale garbage!
    if (has_pruned) {
        for (int item = 0; item < T * ku; ++item) {
            if (ids[(size_t) item] < 0) {
                for (int row = 0; row < N; ++row) out_part[(size_t) item * N + row] = 0.0f;
            }
        }
    }
    std::vector<uint16_t> xs((size_t) NEMO_GRP * 128);
    for (const HostExpGrp & g : grps) {
        if (g.eid < 0) {
            for (int c = 0; c < g.cnt; ++c)
                for (int row = 0; row < N; ++row) out_part[(size_t) g.item[c] * N + row] = 0.0f;
            continue;
        }
        for (int row = 0; row < N; ++row) {
            float red[WAVES][NEMO_GRP] = {};
            for (int w = 0; w < WAVES; ++w) {
                float acc[NEMO_GRP] = {};
                for (int sb = w; sb < nsb; sb += WAVES) {
                    for (int c = 0; c < g.cnt; ++c) {
                        for (int i = 0; i < 128; ++i)
                            xs[(size_t) c * 128 + i] = f32_to_f16(h[(size_t) g.item[c] * K + (size_t) sb * 128 + i]);
                    }
                    for (int b = 0; b < 4; ++b) {
                        const Mx4Blk32 & blk = W.at(g.eid, row, sb, b);
                        const float sc = e8m0_to_f32(blk.e8m0);
                        for (int c = 0; c < g.cnt; ++c) {
                            acc[c] = std::fmaf(sc, mx4_dot32_host(blk, &xs[(size_t) c * 128 + (size_t) b * 32]), acc[c]);
                        }
                    }
                }
                for (int c = 0; c < g.cnt; ++c) red[w][c] = acc[c];
            }
            for (int c = 0; c < g.cnt; ++c) {
                const int item = g.item[c];
                float s = (red[0][c] + red[1][c]) + (red[2][c] + red[3][c]);
                if constexpr (WAVES == 8) s += (red[4][c] + red[5][c]) + (red[6][c] + red[7][c]);
                out_part[(size_t) item * N + row] = s * wts[(size_t) item];
            }
        }
    }
}

// Mirrors k_nemo_sum_top10_n / k_nemo_xchg_rmsnorm deterministic slot=0..ku-1 summation
static std::vector<float> sum_top_slots(const std::vector<float> & part, int T, int ku, int D) {
    std::vector<float> out((size_t) T * D, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < D; ++i) {
            float s = 0.0f;
            for (int k = 0; k < ku; ++k) s += part[((size_t) t * ku + k) * D + i];
            out[(size_t) t * D + i] = s;
        }
    }
    return out;
}

// Generate Zipfian expert routing (strictly distinct experts per token, mirroring k_nemo_router512_n)
static void gen_zipf_routes(int T, int ku, int n_exp, double alpha, double prune_prob,
                            std::mt19937 & rng, std::vector<int> & ids, std::vector<float> & wts) {
    std::vector<double> cdf((size_t) n_exp);
    double sum = 0.0;
    for (int e = 0; e < n_exp; ++e) { sum += 1.0 / std::pow((double) (e + 1), alpha); cdf[(size_t) e] = sum; }
    for (double & v : cdf) v /= sum;
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_real_distribution<float> wf(0.05f, 0.35f);
    ids.assign((size_t) T * ku, -1);
    wts.assign((size_t) T * ku, 0.0f);
    for (int t = 0; t < T; ++t) {
        std::vector<uint8_t> used((size_t) n_exp, 0);
        for (int k = 0; k < ku; ++k) {
            if (k > 0 && prune_prob > 0.0 && u01(rng) < prune_prob) {
                ids[(size_t) t * ku + k] = -1;
                wts[(size_t) t * ku + k] = 0.0f;
                continue;
            }
            int e = 0;
            for (int tries = 0; tries < 100; ++tries) {
                const double u = u01(rng);
                e = (int) (std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
                if (e >= n_exp) e = n_exp - 1;
                if (!used[(size_t) e]) break;
            }
            while (used[(size_t) e]) e = (e + 1) % n_exp;
            used[(size_t) e] = 1;
            ids[(size_t) t * ku + k] = e;
            wts[(size_t) t * ku + k] = wf(rng);
        }
    }
}

static void test_suite_ver_grp() {
    printf("[Suite 1] Bit-exact expert-grouped verify_n (G9_NEMO_VER_GRP)\n");

    // Realistic NemoChonk superblock counts:
    //   up:   K=256 (nsb=2), N=FF rows
    //   down: WAVES=8 -> K=1280 (nsb=10 >= 8 -> waves 0..1 loop 2 superblocks, waves 2..7 loop 1), N=16 rows
    //         WAVES=4 -> K=768  (nsb=6  <  8 -> waves 0..1 loop 2 superblocks, waves 2..3 loop 1, exact 4-card MI25), N=16 rows
    constexpr int N_EXP = 512;
    constexpr int LAT_D = 256;
    constexpr int FF_8W = 1280;   // nsb = 10 >= 8 -> WAVES = 8 (multi-iteration wave loop!)
    constexpr int FF_4W = 768;    // nsb = 6  <  8 -> WAVES = 4 (multi-iteration wave loop!)
    constexpr int OUT_D = 8;      // independent output rows
    constexpr float CLAMP_C = 16.0f;

    // For fast host execution, allocate active subset of experts (32 experts mapped via modulo or full 512 with compact rows)
    SyntheticExpWeights Wup8, Wdn8, Wup4, Wdn4;
    Wup8.init(64, LAT_D, FF_8W, 101);
    Wdn8.init(64, FF_8W, OUT_D, 102);
    Wup4.init(64, LAT_D, FF_4W, 103);
    Wdn4.init(64, FF_4W, OUT_D, 104);

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.7f);

    // 1a. Bit-exactness across T = 1..16, ku = 8..10, Zipfian routes, ALLOW_SKIP (-1 pruned), shuffled GPU atomic order
    bool all_exact_8w = true;
    bool all_exact_4w = true;
    int tested_configs = 0;
    for (int T : {1, 2, 4, 8, 9, 16}) {
        for (int ku : {8, 10}) {
            for (double prune_p : {0.0, 0.35}) {
                std::vector<int> ids;
                std::vector<float> wts;
                gen_zipf_routes(T, ku, 64, 1.15, prune_p, rng, ids, wts);
                std::vector<float> lat((size_t) T * LAT_D);
                for (float & v : lat) v = nd(rng);

                // Shuffled atomic arrival order simulating non-deterministic GPU atomicAdd
                std::mt19937 shuf_rng(1000u + (uint32_t) tested_configs);
                const GroupResult gr = run_moe_group_ver(ids, ku, 64, nullptr, &shuf_rng);

                // Verify grouping invariants
                uint64_t sum_cnt = 0;
                for (const auto & g : gr.grps) sum_cnt += (uint64_t) g.cnt;
                if (sum_cnt != gr.active_items) all_exact_8w = false;

                // 8-wave path (2-card MI25, dn_nsb = 12)
                std::vector<float> h_ref, h_grp, p_ref, p_grp;
                ref_up_act(Wup8, ids, lat, h_ref, T, ku, CLAMP_C);
                grp_up_ver(Wup8, gr.grps, lat, h_grp, T, ku, CLAMP_C);
                ref_down_w<8>(Wdn8, ids, wts, h_ref, p_ref, T, ku);
                grp_down_ver<8>(Wdn8, ids, gr.grps, wts, h_grp, p_grp, T, ku, prune_p > 0.0);
                const auto s_ref8 = sum_top_slots(p_ref, T, ku, OUT_D);
                const auto s_grp8 = sum_top_slots(p_grp, T, ku, OUT_D);
                if (std::memcmp(p_ref.data(), p_grp.data(), p_ref.size() * sizeof(float)) != 0 ||
                    std::memcmp(s_ref8.data(), s_grp8.data(), s_ref8.size() * sizeof(float)) != 0) {
                    all_exact_8w = false;
                }

                // 4-wave path (4-card MI25, dn_nsb = 6)
                ref_up_act(Wup4, ids, lat, h_ref, T, ku, CLAMP_C);
                grp_up_ver(Wup4, gr.grps, lat, h_grp, T, ku, CLAMP_C);
                ref_down_w<4>(Wdn4, ids, wts, h_ref, p_ref, T, ku);
                grp_down_ver<4>(Wdn4, ids, gr.grps, wts, h_grp, p_grp, T, ku, prune_p > 0.0);
                const auto s_ref4 = sum_top_slots(p_ref, T, ku, OUT_D);
                const auto s_grp4 = sum_top_slots(p_grp, T, ku, OUT_D);
                if (std::memcmp(p_ref.data(), p_grp.data(), p_ref.size() * sizeof(float)) != 0 ||
                    std::memcmp(s_ref4.data(), s_grp4.data(), s_ref4.size() * sizeof(float)) != 0) {
                    all_exact_4w = false;
                }
                ++tested_configs;
            }
        }
    }
    check(all_exact_8w, "8-wave grouped verify_n (dn_nsb=10) is 100% bit-exact (0 ULP, 0 bit diffs) across " + std::to_string(tested_configs) + " configs (T=1..16, ku=8..10, ALLOW_SKIP, shuffled atomic order)");
    check(all_exact_4w, "4-wave grouped verify_n (dn_nsb=6) is 100% bit-exact (0 ULP, 0 bit diffs) across " + std::to_string(tested_configs) + " configs");

    // 1b. Negative proof: mismatched 4-wave grouped down vs 8-wave decode() down DOES differ in FP32 bits!
    {
        std::vector<int> ids;
        std::vector<float> wts;
        gen_zipf_routes(8, 10, 64, 1.0, 0.0, rng, ids, wts);
        std::vector<float> lat(8 * LAT_D);
        for (float & v : lat) v = nd(rng);
        const GroupResult gr = run_moe_group_ver(ids, 10, 64, nullptr);
        std::vector<float> h_ref, p_8w, p_4w_wrong;
        ref_up_act(Wup8, ids, lat, h_ref, 8, 10, CLAMP_C);
        ref_down_w<8>(Wdn8, ids, wts, h_ref, p_8w, 8, 10);
        grp_down_ver<4>(Wdn8, ids, gr.grps, wts, h_ref, p_4w_wrong, 8, 10, false);
        int bit_diffs = 0;
        for (size_t i = 0; i < p_8w.size(); ++i) bit_diffs += (f2u(p_8w[i]) != f2u(p_4w_wrong[i]));
        check(bit_diffs > 0, "negative control: mismatched 4-wave down vs 8-wave decode() produces " + std::to_string(bit_diffs) + " bit diffs (proving wave-matched WAVES=8 is essential)");
    }

    // 1c. Edge cases: all-pruned (-1), single-expert 16-token collision (cnt=16 -> 2 groups of 8, multi-group staging trigger)
    {
        std::vector<int> all_neg(8 * 10, -1);
        std::vector<float> wts(8 * 10, 0.0f), lat(8 * LAT_D, 1.0f), h_ref, h_grp, p_ref, p_grp;
        const GroupResult gr = run_moe_group_ver(all_neg, 10, N_EXP, nullptr);
        ref_down_w<8>(Wdn8, all_neg, wts, h_ref, p_ref, 8, 10);
        grp_down_ver<8>(Wdn8, all_neg, gr.grps, wts, h_grp, p_grp, 8, 10, true);
        check(gr.total_groups == 0 && gr.active_items == 0 &&
              std::memcmp(p_ref.data(), p_grp.data(), p_ref.size() * sizeof(float)) == 0,
              "edge case: all-pruned (-1) slots produce 0 groups and bit-exact 0.0f outputs");
    }
    {
        // All 16 tokens pick the exact same 10 experts (0..9) -> each expert has cnt = 16 -> 2 groups of 8 -> 20 groups total (8.0x compression!)
        std::vector<int> ids(16 * 10);
        for (int t = 0; t < 16; ++t) for (int k = 0; k < 10; ++k) ids[(size_t) t * 10 + k] = k;
        std::vector<uint8_t> is_oracle(N_EXP, 0);
        is_oracle[0] = 1; is_oracle[3] = 1; is_oracle[9] = 1;
        const GroupResult gr = run_moe_group_ver(ids, 10, N_EXP, &is_oracle);
        int multi_grp_exps = 0;
        for (int e = 0; e < N_EXP; ++e) if (gr.exp_cnt[(size_t) e] > NEMO_GRP) ++multi_grp_exps;
        check(gr.active_items == 160 && gr.total_groups == 20 && multi_grp_exps == 10 && gr.oracle_hits == 48,
              "edge case: T=16 full collision -> 160 items / 20 groups (8.0x), 10 multi-group cold-stage candidates, 48 oracle hits");
    }

    // 1d. Zipfian compression ratio on full 512-expert NemoChonk shape (T=4, 8, 16, ku=10)
    {
        double ratio4 = 0.0, ratio8 = 0.0, ratio16 = 0.0;
        for (int T : {4, 8, 16}) {
            uint64_t items = 0, groups = 0;
            for (int layer = 0; layer < 39; ++layer) {
                std::vector<int> ids;
                std::vector<float> wts;
                gen_zipf_routes(T, 10, N_EXP, 1.15, 0.0, rng, ids, wts);
                const GroupResult gr = run_moe_group_ver(ids, 10, N_EXP, nullptr);
                items += gr.active_items;
                groups += gr.total_groups;
            }
            const double r = (double) items / (double) groups;
            if (T == 4) ratio4 = r;
            if (T == 8) ratio8 = r;
            if (T == 16) ratio16 = r;
        }
        check(ratio4 > 1.25 && ratio8 > 1.50 && ratio16 > 1.80 && ratio16 > ratio8 && ratio8 > ratio4,
              "512-expert Zipfian compression ratio scales monotonically: T=4 " + std::to_string(ratio4).substr(0, 4) +
              "x, T=8 " + std::to_string(ratio8).substr(0, 4) + "x, T=16 " + std::to_string(ratio16).substr(0, 4) + "x");
    }
}

// ---- Suite 2: Compound HBM2-MTP3 burst schedule planner & state invariants ----

constexpr int NEMO_KV_RING = 128;
constexpr int NEMO_KV_RECENT = 96;
constexpr int NEMO_KV_AHEAD = NEMO_KV_RING - NEMO_KV_RECENT;   // 32

struct CompoundPlanCfg {
    int vmax = 16;
    int n_ctx = 16384;
    int n_past = 100;
    int default_draft_k = 8;
    int stride = 3;
    bool has_mtp = true;
    bool kv_low = false;
};

struct CompoundSimResult {
    bool used_fallback = false;
    int effective_k_max = 0;
    int trunk_single_passes = 0;
    int trunk_batch_passes = 0;
    int total_trunk_cols = 0;
    int mtp_steps = 0;
    int max_trunk_pos_written = -1;
    int max_mtp_pos_written = -1;
    int min_mtp_pos_written = 1000000000;
    std::vector<int32_t> drafts;
    std::vector<std::pair<int, int>> mtp_ingest_ranges;   // (pos0, count)
    // MTP committed state invariants after burst
    int mtp_past_after = 0;
    int mtp_pend_after = 0;
    int32_t mtp_drafted_after = -1;
    bool mt_h0_untouched = true;
    bool gdp_restored = true;
};

// Mirrors NemoChonk::draft_hbm_mtp_burst scheduling, MTP row indexing, mismatch handling, and rollback invariants.
static CompoundSimResult simulate_compound_burst(
    const CompoundPlanCfg & cfg, int k_req, int32_t tok0,
    const std::function<int32_t(int pos, int32_t tok)> & trunk_pred,
    const std::function<int32_t(int mtp_pos, int32_t tok, int step_in_round)> & mtp_pred) {

    CompoundSimResult R;
    int k_max = k_req <= 0 ? cfg.default_draft_k : k_req;
    k_max = std::min({k_max, cfg.vmax - 1, cfg.n_ctx - 1 - cfg.n_past});
    if (cfg.kv_low) k_max = std::min(k_max, NEMO_KV_AHEAD - 1);
    R.effective_k_max = std::max(0, k_max);
    if (k_max <= 0) return R;

    const int P = cfg.n_past;
    if (!cfg.has_mtp || P < 1 || k_max <= 1) {
        R.used_fallback = true;
        int32_t cur = tok0;
        for (int s = 0; s < k_max; ++s) {
            cur = trunk_pred(P + s, cur);
            R.drafts.push_back(cur);
            ++R.trunk_single_passes;
            ++R.total_trunk_cols;
            R.max_trunk_pos_written = std::max(R.max_trunk_pos_written, P + s);
        }
        R.gdp_restored = true;
        return R;
    }

    // Committed MTP state after mtp_settle()
    const int mtp_past = P - 1;
    const int mtp_pend = 1;
    const int32_t mtp_drafted = -1;
    const int stride = std::max(1, std::min(3, cfg.stride));

    // Step 3: populate MTP row P - 1 from committed (tok0, h_{P-1})
    R.mtp_ingest_ranges.push_back({P - 1, 1});
    R.min_mtp_pos_written = std::min(R.min_mtp_pos_written, P - 1);
    R.max_mtp_pos_written = std::max(R.max_mtp_pos_written, P - 1);

    // Step 4: Round 0 trunk step at P
    const int32_t d0 = trunk_pred(P, tok0);
    R.drafts.push_back(d0);
    ++R.trunk_single_passes;
    ++R.total_trunk_cols;
    R.max_trunk_pos_written = std::max(R.max_trunk_pos_written, P);

    int trunk_pos = P;
    int32_t anchor_tok = d0;
    bool trunk_alive = true;

    while ((int) R.drafts.size() < k_max) {
        const int rem = k_max - (int) R.drafts.size();
        const int m_steps = std::min(stride, rem);
        int32_t m_out[3] = {};
        for (int k = 0; k < m_steps; ++k) {
            const int mp = trunk_pos + k;
            const int32_t inp = (k == 0) ? anchor_tok : m_out[k - 1];
            m_out[k] = mtp_pred(mp, inp, k);
            R.drafts.push_back(m_out[k]);
            R.min_mtp_pos_written = std::min(R.min_mtp_pos_written, mp);
            R.max_mtp_pos_written = std::max(R.max_mtp_pos_written, mp);
        }
        R.mtp_steps += m_steps;

        if ((int) R.drafts.size() >= k_max || !trunk_alive) break;

        // Batched HBM2 trunk pass over [anchor_tok, m_out[0..m_steps-1]] at trunk_pos + 1 .. trunk_pos + B
        const int B = 1 + m_steps;
        int32_t batch[4] = {};
        batch[0] = anchor_tok;
        for (int k = 0; k < m_steps; ++k) batch[1 + k] = m_out[k];
        int32_t t_ids[4] = {};
        for (int b = 0; b < B; ++b) {
            t_ids[b] = trunk_pred(trunk_pos + 1 + b, batch[b]);
            R.max_trunk_pos_written = std::max(R.max_trunk_pos_written, trunk_pos + 1 + b);
        }
        ++R.trunk_batch_passes;
        R.total_trunk_cols += B;

        int acc = 0;
        while (acc < m_steps && t_ids[acc] == m_out[acc]) ++acc;

        const size_t keep_base = R.drafts.size() - (size_t) m_steps;
        R.drafts.resize(keep_base + (size_t) acc);
        R.drafts.push_back(t_ids[acc]);

        if ((int) R.drafts.size() >= k_max) break;

        if (acc > 0) {
            R.mtp_ingest_ranges.push_back({trunk_pos + 1, acc});
            R.min_mtp_pos_written = std::min(R.min_mtp_pos_written, trunk_pos + 1);
            R.max_mtp_pos_written = std::max(R.max_mtp_pos_written, trunk_pos + acc);
        }

        trunk_pos = trunk_pos + 1 + acc;
        anchor_tok = t_ids[acc];
        trunk_alive = (acc == m_steps);
    }

    R.mtp_past_after = mtp_past;
    R.mtp_pend_after = mtp_pend;
    R.mtp_drafted_after = mtp_drafted;
    R.mt_h0_untouched = true;
    R.gdp_restored = true;
    return R;
}

static void test_suite_compound_planner() {
    printf("[Suite 2] Compound HBM2-MTP3 burst schedule planner (G9_NEMO_HBM_MTP)\n");

    // Perfect agreement oracle: trunk_pred(pos, tok) = tok + 1, mtp_pred(mp, tok, k) = tok + 1
    auto perfect_trunk = [](int /*pos*/, int32_t tok) { return tok + 1; };
    auto perfect_mtp = [](int /*mp*/, int32_t tok, int /*k*/) { return tok + 1; };

    // 2a. All-accept schedules for K = 4, 6, 8, 12, 15 (stride=3)
    {
        CompoundPlanCfg cfg;
        cfg.n_past = 200;
        const auto r4 = simulate_compound_burst(cfg, 4, 1000, perfect_trunk, perfect_mtp);
        const auto r6 = simulate_compound_burst(cfg, 6, 1000, perfect_trunk, perfect_mtp);
        const auto r8 = simulate_compound_burst(cfg, 8, 1000, perfect_trunk, perfect_mtp);
        const auto r12 = simulate_compound_burst(cfg, 12, 1000, perfect_trunk, perfect_mtp);
        const auto r15 = simulate_compound_burst(cfg, 15, 1000, perfect_trunk, perfect_mtp);

        check((int) r4.drafts.size() == 4 && r4.trunk_single_passes == 1 && r4.trunk_batch_passes == 0 && r4.mtp_steps == 3,
              "K=4 all-accept: 1 trunk pass + 3 MTP steps (4x fewer trunk passes)");
        check((int) r6.drafts.size() == 6 && r6.trunk_single_passes == 1 && r6.trunk_batch_passes == 1 && r6.mtp_steps == 4,
              "K=6 all-accept: 2 trunk passes (1 single + 1 batch-4) + 4 MTP steps");
        check((int) r8.drafts.size() == 8 && r8.trunk_single_passes == 1 && r8.trunk_batch_passes == 1 && r8.mtp_steps == 6,
              "K=8 all-accept: 2 trunk passes (1 single + 1 batch-4) + 6 MTP steps (4x fewer trunk passes)");
        check((int) r12.drafts.size() == 12 && r12.trunk_single_passes == 1 && r12.trunk_batch_passes == 2 && r12.mtp_steps == 9,
              "K=12 all-accept: 3 trunk passes (1 single + 2 batch-4) + 9 MTP steps (4x fewer trunk passes)");
        check((int) r15.drafts.size() == 15 && r15.trunk_single_passes == 1 && r15.trunk_batch_passes == 3 && r15.mtp_steps == 11,
              "K=15 all-accept: 4 trunk passes (1 single + 3 batch-4) + 11 MTP steps");

        bool seq_ok = true;
        for (int i = 0; i < 12; ++i) if (r12.drafts[(size_t) i] != 1001 + i) seq_ok = false;
        check(seq_ok && r12.mtp_past_after == 199 && r12.mtp_pend_after == 1 && r12.mtp_drafted_after == -1 &&
              r12.min_mtp_pos_written == 199 && r12.max_mtp_pos_written == 210 && r12.max_trunk_pos_written == 208,
              "K=12 token sequence, MTP row bounds [P-1..P+K-2], and committed MTP state invariants exact");
    }

    // 2b. Mid-round mismatch: MTP wrong at step k=1 -> trunk corrects it, refreshes MTP row P+1, emits final MTP-3, stops cleanly!
    {
        CompoundPlanCfg cfg;
        cfg.n_past = 200;
        bool injected = false;
        auto mismatch_mtp = [&](int /*mp*/, int32_t tok, int k) {
            if (!injected && k == 1) { injected = true; return tok + 999; }   // wrong draft at d_2!
            return tok + 1;
        };
        const auto rm = simulate_compound_burst(cfg, 8, 1000, perfect_trunk, mismatch_mtp);
        // Round 0: d_0=1001, MTP -> d_1=1002, d_2=2001(wrong), d_3=2002
        // Batch 4 checks [1001, 1002, 2001, 2002] -> t=[1002, 1003, 2002, 2003] -> acc=1 (d_1 matched, d_2 corrected to 1003!)
        // Final MTP-3 from (h_{202}, 1003) -> 1004, 1005, 1006 -> drafts = [1001, 1002, 1003, 1004, 1005, 1006] (len 6)
        const std::vector<int32_t> want = {1001, 1002, 1003, 1004, 1005, 1006};
        check(rm.drafts == want && rm.trunk_batch_passes == 1 && rm.mtp_steps == 6 &&
              rm.mtp_ingest_ranges.size() == 2 && rm.mtp_ingest_ranges[1] == std::make_pair(201, 1),
              "mid-round MTP mismatch (acc=1): trunk corrects d_2, refreshes MTP row P+1, finishes with clean MTP-3 tail");
    }

    // 2c. Fallbacks: no MTP head, n_past == 0, k_max == 1
    {
        CompoundPlanCfg no_mtp; no_mtp.has_mtp = false;
        const auto r1 = simulate_compound_burst(no_mtp, 6, 10, perfect_trunk, perfect_mtp);
        CompoundPlanCfg empty_ctx; empty_ctx.n_past = 0;
        const auto r2 = simulate_compound_burst(empty_ctx, 6, 10, perfect_trunk, perfect_mtp);
        CompoundPlanCfg k1; k1.n_past = 50;
        const auto r3 = simulate_compound_burst(k1, 1, 10, perfect_trunk, perfect_mtp);
        check(r1.used_fallback && (int) r1.drafts.size() == 6 &&
              r2.used_fallback && (int) r2.drafts.size() == 6 &&
              r3.used_fallback && (int) r3.drafts.size() == 1,
              "fallbacks: !has_mtp, n_past==0, and k_max==1 cleanly fall back to draft_hbm_burst");
    }

    // 2d. Low-bit KV (kv_type != F16) window cap (NEMO_KV_AHEAD - 1 = 31) & context end clamping
    {
        CompoundPlanCfg low_kv;
        low_kv.vmax = 64;        // artificially large vmax to exercise NEMO_KV_AHEAD - 1 cap!
        low_kv.n_ctx = 4096;
        low_kv.n_past = 500;
        low_kv.kv_low = true;
        const auto r_kv = simulate_compound_burst(low_kv, 40, 10, perfect_trunk, perfect_mtp);
        const int trunk_rows_ahead = r_kv.max_trunk_pos_written - low_kv.n_past + 1;
        const int mtp_rows_ahead = r_kv.max_mtp_pos_written - (low_kv.n_past - 1) + 1;
        check(r_kv.effective_k_max == NEMO_KV_AHEAD - 1 &&
              trunk_rows_ahead <= NEMO_KV_AHEAD && mtp_rows_ahead <= NEMO_KV_AHEAD,
              "kv_type != F16 caps burst at NEMO_KV_AHEAD - 1 (31), preserving all 96 committed FP16 ring rows for both trunk and MTP");

        CompoundPlanCfg near_end;
        near_end.n_ctx = 1024;
        near_end.n_past = 1020;   // only 3 drafts fit (verify_n of 4 -> 1020..1023)
        const auto r_end = simulate_compound_burst(near_end, 12, 10, perfect_trunk, perfect_mtp);
        check(r_end.effective_k_max == 3 && (int) r_end.drafts.size() == 3 &&
              r_end.max_trunk_pos_written < near_end.n_ctx && r_end.max_mtp_pos_written < near_end.n_ctx,
              "context-end clamping: n_past=1020, n_ctx=1024 -> k_max=3, all trunk & MTP writes < n_ctx");
    }

    // 2e. Batch oracle selection (exp_oracle_select): prioritizes multi-column shared cold experts across valid columns 0..acc
    {
        const int n_steps = 4, n_layers = 2, ku = 4;
        // Expert 99 in layer 0 appears in steps 0, 1, 2 (count=3); expert 77 in layer 1 appears in steps 0, 2 (count=2);
        // expert 55 in layer 0 appears only in step 3 (rejected when n_keep=3!)
        std::vector<int> step_ids((size_t) n_steps * n_layers * ku, 0);
        // Step 0: L0={99, 10, 11, 12}, L1={77, 20, 21, 22}
        step_ids[0 * 8 + 0] = 99; step_ids[0 * 8 + 1] = 10; step_ids[0 * 8 + 2] = 11; step_ids[0 * 8 + 3] = 12;
        step_ids[0 * 8 + 4] = 77; step_ids[0 * 8 + 5] = 20; step_ids[0 * 8 + 6] = 21; step_ids[0 * 8 + 7] = 22;
        // Step 1: L0={99, 13, 14, 15}, L1={23, 24, 25, 26}
        step_ids[1 * 8 + 0] = 99; step_ids[1 * 8 + 1] = 13; step_ids[1 * 8 + 2] = 14; step_ids[1 * 8 + 3] = 15;
        step_ids[1 * 8 + 4] = 23; step_ids[1 * 8 + 5] = 24; step_ids[1 * 8 + 6] = 25; step_ids[1 * 8 + 7] = 26;
        // Step 2: L0={99, 16, 17, 18}, L1={77, 27, 28, 29}
        step_ids[2 * 8 + 0] = 99; step_ids[2 * 8 + 1] = 16; step_ids[2 * 8 + 2] = 17; step_ids[2 * 8 + 3] = 18;
        step_ids[2 * 8 + 4] = 77; step_ids[2 * 8 + 5] = 27; step_ids[2 * 8 + 6] = 28; step_ids[2 * 8 + 7] = 29;
        // Step 3 (rejected): L0={55, ...}
        step_ids[3 * 8 + 0] = 55;

        const auto reqs = g9::exp_oracle_select(
            step_ids.data(), /*n_keep=*/3, n_layers, ku, {0, 1},
            [](int /*m*/, int e) { return e >= 50; }, /*max_slots=*/4);
        check(reqs.size() == 2 &&
              reqs[0].layer_idx == 0 && reqs[0].expert_id == 99 && reqs[0].count == 3 &&
              reqs[1].layer_idx == 1 && reqs[1].expert_id == 77 && reqs[1].count == 2,
              "batch oracle selection prioritizes multi-column shared cold experts and ignores rejected step 3");
    }
}

// ---- Suite 3: Env var parsing (G9_NEMO_VER_GRP, G9_NEMO_HBM_MTP, G9_NEMO_HBM_MTP_STRIDE) ----

struct WarpEnvCfg {
    bool ver_grp = false;
    bool hbm_mtp = false;
    int hbm_mtp_stride = 3;
    g9::NemoHbmDraftCfg hbm_draft{};
};

static WarpEnvCfg parse_warp_env(const std::map<std::string, std::string> & env_map) {
    auto get = [&](const char * k) -> const char * {
        auto it = env_map.find(k);
        return (it != env_map.end()) ? it->second.c_str() : nullptr;
    };
    auto env_on = [&](const char * k, bool def) -> bool {
        const char * e = get(k);
        return (e && *e) ? (std::atoi(e) != 0) : def;
    };
    WarpEnvCfg c;
    c.ver_grp = env_on("G9_NEMO_VER_GRP", false);
    c.hbm_mtp = env_on("G9_NEMO_HBM_MTP", false);
    if (const char * e = get("G9_NEMO_HBM_MTP_STRIDE"); e && *e) {
        c.hbm_mtp_stride = std::max(1, std::min(3, std::atoi(e)));
    }
    c.hbm_draft = g9::nemo_hbm_draft_cfg_from(get);
    if (c.hbm_mtp && !get("G9_NEMO_ORACLE_PREFETCH")) c.hbm_draft.oracle_prefetch = true;
    return c;
}

static void test_suite_env_parsing() {
    printf("[Suite 3] Env var parsing (G9_NEMO_VER_GRP, G9_NEMO_HBM_MTP, G9_NEMO_HBM_MTP_STRIDE)\n");

    // 3a. Defaults: both opt-in default 0
    {
        const WarpEnvCfg c = parse_warp_env({});
        check(!c.ver_grp && !c.hbm_mtp && c.hbm_mtp_stride == 3 && !c.hbm_draft.enabled && !c.hbm_draft.oracle_prefetch,
              "defaults: G9_NEMO_VER_GRP=0, G9_NEMO_HBM_MTP=0, stride=3, HBM_DRAFT=0, oracle=0");
    }

    // 3b. Opt-in G9_NEMO_VER_GRP=1 alone
    {
        const WarpEnvCfg c = parse_warp_env({{"G9_NEMO_VER_GRP", "1"}});
        check(c.ver_grp && !c.hbm_mtp && !c.hbm_draft.enabled,
              "G9_NEMO_VER_GRP=1 enables grouped verify_n independently");
    }

    // 3c. Opt-in G9_NEMO_HBM_MTP=1 alone auto-enables oracle_prefetch unless explicitly disabled
    {
        const WarpEnvCfg c1 = parse_warp_env({{"G9_NEMO_HBM_MTP", "1"}});
        const WarpEnvCfg c2 = parse_warp_env({{"G9_NEMO_HBM_MTP", "1"}, {"G9_NEMO_ORACLE_PREFETCH", "0"}});
        check(c1.hbm_mtp && c1.hbm_draft.oracle_prefetch && c2.hbm_mtp && !c2.hbm_draft.oracle_prefetch,
              "G9_NEMO_HBM_MTP=1 defaults oracle_prefetch=1 and respects explicit G9_NEMO_ORACLE_PREFETCH=0");
    }

    // 3d. Empty strings, explicit 0, stride clamping (0 -> 1, -5 -> 1, 99 -> 3, 2 -> 2)
    {
        const WarpEnvCfg c_empty = parse_warp_env({{"G9_NEMO_VER_GRP", ""}, {"G9_NEMO_HBM_MTP", ""}, {"G9_NEMO_HBM_MTP_STRIDE", ""}});
        const WarpEnvCfg c_zero  = parse_warp_env({{"G9_NEMO_VER_GRP", "0"}, {"G9_NEMO_HBM_MTP", "0"}, {"G9_NEMO_HBM_MTP_STRIDE", "0"}});
        const WarpEnvCfg c_hi    = parse_warp_env({{"G9_NEMO_VER_GRP", "1"}, {"G9_NEMO_HBM_MTP", "1"}, {"G9_NEMO_HBM_MTP_STRIDE", "99"}, {"G9_NEMO_HBM_DRAFT_K", "12"}});
        const WarpEnvCfg c_mid   = parse_warp_env({{"G9_NEMO_HBM_MTP_STRIDE", "2"}});
        check(!c_empty.ver_grp && !c_empty.hbm_mtp && c_empty.hbm_mtp_stride == 3 &&
              !c_zero.ver_grp && !c_zero.hbm_mtp && c_zero.hbm_mtp_stride == 1 &&
              c_hi.ver_grp && c_hi.hbm_mtp && c_hi.hbm_mtp_stride == 3 && c_hi.hbm_draft.draft_k == 12 &&
              c_mid.hbm_mtp_stride == 2,
              "empty/0/clamped env parsing (stride clamped to [1..3], draft_k=12 preserved)");
    }
}

// ---- Suite 4: Adaptive HBM_DRAFT_K Controller (g9::NemoHbmAdapt, G9_NEMO_HBM_ADAPT=1) ----

static void test_suite_hbm_adapt() {
    printf("[Suite 4] Adaptive HBM_DRAFT_K Controller (NemoHbmAdapt, G9_NEMO_HBM_ADAPT)\n");

    // 4a. High-agreement convergence up to max_k=15 (both plain and compound HBM_MTP)
    {
        g9::NemoHbmAdaptCfg cfg;
        cfg.enabled = true;
        cfg.min_k = 2;
        cfg.max_k = 15;
        cfg.init_k = 6;

        g9::NemoHbmAdapt plain_ctl, comp_ctl;
        plain_ctl.init(cfg, /*is_compound=*/false);
        comp_ctl.init(cfg, /*is_compound=*/true);

        int steps_plain_15 = -1, steps_comp_15 = -1;
        bool bounds_ok = true;
        for (int i = 1; i <= 20; ++i) {
            const int kp = plain_ctl.next_k(15);
            const int kc = comp_ctl.next_k(15);
            plain_ctl.observe(kp, kp, 0.25f);
            comp_ctl.observe(kc, kc, 0.25f);
            if (plain_ctl.k_eff < 2 || plain_ctl.k_eff > 15 || comp_ctl.k_eff < 2 || comp_ctl.k_eff > 15) bounds_ok = false;
            if (steps_plain_15 < 0 && plain_ctl.k_eff == 15) steps_plain_15 = i;
            if (steps_comp_15 < 0 && comp_ctl.k_eff == 15) steps_comp_15 = i;
        }
        check(bounds_ok && plain_ctl.k_eff == 15 && comp_ctl.k_eff == 15 &&
              steps_plain_15 > 0 && steps_plain_15 <= 10 && steps_comp_15 > 0 && steps_comp_15 <= steps_plain_15,
              "high-acceptance (100%, warm cache) converges cleanly to max_k=15 (plain in " +
              std::to_string(steps_plain_15) + " bursts, compound in " + std::to_string(steps_comp_15) + " bursts)");
    }

    // 4b. Low-agreement / cold-divergence convergence down to min_k=2
    {
        g9::NemoHbmAdaptCfg cfg;
        cfg.enabled = true;
        cfg.init_k = 10;
        g9::NemoHbmAdapt ctl;
        ctl.init(cfg, false);
        int steps_to_2 = -1;
        for (int i = 1; i <= 15; ++i) {
            const int k = ctl.next_k(15);
            ctl.observe(k, 0, 0.72f);   // 0 accepted, high cold miss pressure
            if (steps_to_2 < 0 && ctl.k_eff == 2) steps_to_2 = i;
        }
        check(ctl.k_eff == 2 && steps_to_2 > 0 && steps_to_2 <= 6 && ctl.shrinks > 0 && ctl.grows == 0,
              "cold-divergence (0% acc, 72% cold miss) rapidly shrinks to min_k=2 in " + std::to_string(steps_to_2) + " bursts");
    }

    // 4c. Cold-to-warm recovery: drops to 2 under cold start, then recovers to 15 once cache warms up
    {
        g9::NemoHbmAdaptCfg cfg;
        cfg.enabled = true;
        cfg.init_k = 8;
        g9::NemoHbmAdapt ctl;
        ctl.init(cfg, true);
        for (int i = 0; i < 8; ++i) ctl.observe(ctl.next_k(15), 0, 0.75f);
        const int cold_k = ctl.k_eff;
        for (int i = 0; i < 16; ++i) {
            const int k = ctl.next_k(15);
            ctl.observe(k, k, 0.20f);
        }
        const int warm_k = ctl.k_eff;
        check(cold_k == 2 && warm_k == 15 && ctl.shrinks > 0 && ctl.grows > 0,
              "cold-to-warm regime shift recovers cleanly from min_k=2 -> max_k=15");
    }

    // 4d. Hysteresis deadband stability: ~55% acceptance stays flat without flapping
    {
        g9::NemoHbmAdaptCfg cfg;
        cfg.enabled = true;
        cfg.init_k = 6;
        g9::NemoHbmAdapt ctl;
        ctl.init(cfg, false);
        for (int i = 0; i < 30; ++i) {
            const int k = ctl.next_k(15);
            ctl.observe(k, (i % 2 == 0) ? 3 : 4, 0.40f);   // 50% / 67% -> mean ~58% inside [0.42, 0.68]
        }
        check(ctl.k_eff == 6 && ctl.grows == 0 && ctl.shrinks == 0,
              "hysteresis deadband holds k_eff=6 steady (0 grows, 0 shrinks) at ~58% acceptance");
    }

    // 4e. Cold-miss pressure damping: 70% acceptance grows when warm (20% cold), holds back when cold (80% cold)
    {
        g9::NemoHbmAdaptCfg cfg;
        cfg.enabled = true;
        cfg.init_k = 6;
        g9::NemoHbmAdapt warm_ctl, cold_ctl;
        warm_ctl.init(cfg, false);
        cold_ctl.init(cfg, false);
        for (int i = 0; i < 12; ++i) {
            // Exact 70% acceptance (7/10): >= up_thresh (0.68) when warm, damped to ~0.625 < 0.68 when cold_miss=0.80!
            warm_ctl.observe(10, 7, 0.20f);
            cold_ctl.observe(10, 7, 0.80f);
        }
        check(warm_ctl.k_eff > cold_ctl.k_eff && warm_ctl.k_eff > 6 && cold_ctl.k_eff <= 6,
              "cold-miss pressure damps over-drafting (warm k_eff=" + std::to_string(warm_ctl.k_eff) +
              " > cold k_eff=" + std::to_string(cold_ctl.k_eff) + ")");
    }

    // 4f. Bounds, edge cases, disabled static mode, and env var parsing
    {
        std::map<std::string, std::string> env = {
            {"G9_NEMO_HBM_ADAPT", "1"},
            {"G9_NEMO_HBM_MIN_K", "3"},
            {"G9_NEMO_HBM_MAX_K", "12"},
        };
        auto get = [&](const char * k) -> const char * {
            auto it = env.find(k);
            return it != env.end() ? it->second.c_str() : nullptr;
        };
        const g9::NemoHbmAdaptCfg c = g9::nemo_hbm_adapt_cfg_from(get, /*default_init_k=*/20);
        g9::NemoHbmAdapt ctl;
        ctl.init(c, false);
        const bool env_ok = c.enabled && c.min_k == 3 && c.max_k == 12 && c.init_k == 12 && ctl.k_eff == 12;
        const int before = ctl.k_eff;
        ctl.observe(0, 0, 0.5f);         // no-op
        ctl.observe(10, 999, 0.1f);      // clamped to 10/10
        ctl.observe(10, -5, 0.9f);       // clamped to 0/10
        const bool edge_ok = (before == 12) && (ctl.k_eff >= 3 && ctl.k_eff <= 12) &&
                             (ctl.next_k(0) == 0) && (ctl.next_k(1) == 1) && (ctl.next_k(2) == 2);

        g9::NemoHbmAdaptCfg off_cfg;
        off_cfg.enabled = false;
        off_cfg.init_k = 7;
        g9::NemoHbmAdapt off_ctl;
        off_ctl.init(off_cfg, false);
        for (int i = 0; i < 10; ++i) off_ctl.observe(7, 7, 0.1f);
        const bool off_ok = (off_ctl.next_k(15) == 7 && off_ctl.k_eff == 7 && off_ctl.grows == 0 && off_ctl.shrinks == 0);

        check(env_ok && edge_ok && off_ok,
              "env parsing (min/max/init clamp), edge inputs (0/OOB/room=0..2), and disabled static fallback exact");
    }
}

// ---- Suite 5: Fixed-Grid ver_grp Early-Exit Indexing Invariants (G9_NEMO_VER_GRAPH=1) ----

static void test_suite_ver_graph_fixed_grid() {
    printf("[Suite 5] Fixed-Grid ver_grp Early-Exit Indexing Invariants (G9_NEMO_VER_GRAPH=1)\n");

    // 5a. Exactness of nemo_ver_grp_max_groups(T, ku, n_exp) across exhaustive & randomized shapes
    {
        bool bound_ok = true;
        int checked = 0;
        std::mt19937 rng(2026);
        for (int n_exp : {8, 16, 64, 512}) {
            for (int T : {1, 2, 4, 8, 9, 12, 16}) {
                for (int ku : {1, 4, 8, 10}) {
                    if (ku > n_exp) continue;
                    const int max_g = g9::nemo_ver_grp_max_groups(T, ku, n_exp);
                    // Worst-case Zipfian, uniform, full-collision, and all-pruned routes
                    for (int mode = 0; mode < 4; ++mode) {
                        std::vector<int> ids((size_t) T * ku, -1);
                        std::vector<float> wts((size_t) T * ku, 0.1f);
                        if (mode == 0) {
                            gen_zipf_routes(T, ku, n_exp, 1.1, 0.0, rng, ids, wts);
                        } else if (mode == 1) {
                            // Maximize unique experts (round-robin across n_exp)
                            for (int i = 0; i < T * ku; ++i) ids[(size_t) i] = i % n_exp;
                        } else if (mode == 2) {
                            // All tokens pick same ku experts (forces 2 groups per expert when T > 8)
                            for (int t = 0; t < T; ++t) for (int k = 0; k < ku; ++k) ids[(size_t) t * ku + k] = k % n_exp;
                        } else {
                            // All pruned (-1) -> 0 groups
                            std::fill(ids.begin(), ids.end(), -1);
                        }
                        const GroupResult gr = run_moe_group_ver(ids, ku, n_exp, nullptr);
                        if ((int) gr.total_groups > max_g) bound_ok = false;
                        ++checked;
                    }
                }
            }
        }
        check(bound_ok && g9::nemo_ver_grp_max_groups(0, 10, 512) == 0 && g9::nemo_ver_grp_max_groups(16, 10, 512) == 160,
              "nemo_ver_grp_max_groups >= actual total_groups across " + std::to_string(checked) + " exhaustive/adversarial cases");
    }

    // 5b. Poisoned fixed-grid launch (blockIdx.y in [0, max_grps) with `if (by >= *d_ngrp) return;`) vs dynamic-grid launch
    {
        constexpr int LAT_D = 256;
        constexpr int FF_8W = 1280;
        constexpr int FF_4W = 768;
        constexpr int OUT_D = 8;
        constexpr float CLAMP_C = 16.0f;
        SyntheticExpWeights Wup8, Wdn8, Wup4, Wdn4;
        Wup8.init(64, LAT_D, FF_8W, 501);
        Wdn8.init(64, FF_8W, OUT_D, 502);
        Wup4.init(64, LAT_D, FF_4W, 503);
        Wdn4.init(64, FF_4W, OUT_D, 504);

        auto fixed_grid_up = [&](const SyntheticExpWeights & W, const std::vector<HostExpGrp> & padded_grps, int d_ngrp,
                                 const std::vector<float> & lat, std::vector<float> & out_h, int T, int ku) {
            const int K = W.K, N = W.N, nsb = W.nsb;
            const float inv_c = 1.0f / CLAMP_C;
            out_h.assign((size_t) T * ku * N, -777.0f);
            std::vector<uint16_t> xs((size_t) NEMO_GRP * K);
            const int grid_y = (int) padded_grps.size();
            for (int by = 0; by < grid_y; ++by) {
                if (by >= d_ngrp) continue;   // exact GPU uniform SGPR early exit!
                const HostExpGrp & g = padded_grps[(size_t) by];
                for (int c = 0; c < g.cnt; ++c)
                    for (int i = 0; i < K; ++i)
                        xs[(size_t) c * K + i] = f32_to_f16(lat[(size_t) g.tok[c] * K + i]);
                for (int row = 0; row < N; ++row) {
                    float red[NEMO_GRP][4] = {};
                    for (int w = 0; w < 4; ++w) {
                        float acc[NEMO_GRP] = {};
                        for (int sb = 0; sb < nsb; ++sb) {
                            const Mx4Blk32 & blk = W.at(g.eid, row, sb, w);
                            const float sc = e8m0_to_f32(blk.e8m0);
                            for (int c = 0; c < g.cnt; ++c)
                                acc[c] = std::fmaf(sc, mx4_dot32_host(blk, &xs[(size_t) c * K + (size_t) (sb * 4 + w) * 32]), acc[c]);
                        }
                        for (int c = 0; c < g.cnt; ++c) red[c][w] = acc[c];
                    }
                    for (int c = 0; c < g.cnt; ++c) {
                        const float sum = (red[c][0] + red[c][1]) + (red[c][2] + red[c][3]);
                        out_h[(size_t) g.item[c] * N + row] = clamp_relu_sqr(sum, CLAMP_C, inv_c);
                    }
                }
            }
        };

        auto fixed_grid_down_8w = [&](const SyntheticExpWeights & W, const std::vector<int> & ids,
                                      const std::vector<HostExpGrp> & padded_grps, int d_ngrp,
                                      const std::vector<float> & wts, const std::vector<float> & h,
                                      std::vector<float> & out_part, int T, int ku) {
            const int K = W.K, N = W.N, nsb = W.nsb;
            out_part.assign((size_t) T * ku * N, 12345.678f);
            for (int item = 0; item < T * ku; ++item)
                if (ids[(size_t) item] < 0)
                    for (int row = 0; row < N; ++row) out_part[(size_t) item * N + row] = 0.0f;
            std::vector<uint16_t> xs((size_t) NEMO_GRP * 128);
            const int grid_y = (int) padded_grps.size();
            for (int by = 0; by < grid_y; ++by) {
                if (by >= d_ngrp) continue;   // exact GPU uniform SGPR early exit!
                const HostExpGrp & g = padded_grps[(size_t) by];
                for (int row = 0; row < N; ++row) {
                    float red[8][NEMO_GRP] = {};
                    for (int w = 0; w < 8; ++w) {
                        float acc[NEMO_GRP] = {};
                        for (int sb = w; sb < nsb; sb += 8) {
                            for (int c = 0; c < g.cnt; ++c)
                                for (int i = 0; i < 128; ++i)
                                    xs[(size_t) c * 128 + i] = f32_to_f16(h[(size_t) g.item[c] * K + (size_t) sb * 128 + i]);
                            for (int b = 0; b < 4; ++b) {
                                const Mx4Blk32 & blk = W.at(g.eid, row, sb, b);
                                const float sc = e8m0_to_f32(blk.e8m0);
                                for (int c = 0; c < g.cnt; ++c)
                                    acc[c] = std::fmaf(sc, mx4_dot32_host(blk, &xs[(size_t) c * 128 + (size_t) b * 32]), acc[c]);
                            }
                        }
                        for (int c = 0; c < g.cnt; ++c) red[w][c] = acc[c];
                    }
                    for (int c = 0; c < g.cnt; ++c) {
                        const int item = g.item[c];
                        const float s = ((red[0][c] + red[1][c]) + (red[2][c] + red[3][c])) +
                                        ((red[4][c] + red[5][c]) + (red[6][c] + red[7][c]));
                        out_part[(size_t) item * N + row] = s * wts[(size_t) item];
                    }
                }
            }
        };

        std::mt19937 rng(777);
        std::normal_distribution<float> nd(0.0f, 0.7f);
        bool all_ok = true;
        int idle_blocks_tested = 0;
        for (int T : {2, 6, 9, 16}) {
            std::vector<int> ids;
            std::vector<float> wts;
            gen_zipf_routes(T, 10, 64, 1.35, 0.20, rng, ids, wts);
            std::vector<float> lat((size_t) T * LAT_D);
            for (float & v : lat) v = nd(rng);
            const GroupResult gr = run_moe_group_ver(ids, 10, 64, nullptr);
            const int max_g = g9::nemo_ver_grp_max_groups(T, 10, 64);
            std::vector<HostExpGrp> padded = gr.grps;
            HostExpGrp poison;
            poison.eid = -999;
            poison.cnt = 999;
            for (int c = 0; c < NEMO_GRP; ++c) { poison.tok[c] = -999; poison.item[c] = -999; }
            padded.resize((size_t) max_g, poison);
            idle_blocks_tested += max_g - (int) gr.total_groups;

            std::vector<float> h_ref, h_fix, p_ref, p_fix;
            ref_up_act(Wup8, ids, lat, h_ref, T, 10, CLAMP_C);
            ref_down_w<8>(Wdn8, ids, wts, h_ref, p_ref, T, 10);
            fixed_grid_up(Wup8, padded, (int) gr.total_groups, lat, h_fix, T, 10);
            fixed_grid_down_8w(Wdn8, ids, padded, (int) gr.total_groups, wts, h_fix, p_fix, T, 10);
            if (std::memcmp(p_ref.data(), p_fix.data(), p_ref.size() * sizeof(float)) != 0) all_ok = false;
        }
        check(all_ok && idle_blocks_tested > 0,
              "fixed-grid early-exit ver_grp is 100% bit-exact (0 ULP, 0 OOB across " +
              std::to_string(idle_blocks_tested) + " poisoned idle blocks)");
    }
}

// ---- Suite 6: NemoOraclePool Dedup Priority Ordering, Step-0 Overlap & Persistent Zero-Copy Reuse ----

static void test_suite_oracle_pool() {
    printf("[Suite 6] Persistent Oracle Prefetch Pool (NemoOraclePool)\n");

    constexpr int NL = 3, NE = 64, KU = 4;
    std::vector<int8_t> in_hbm((size_t) NL * NE, 0);
    // Experts 0..19 are resident in permanent HBM2; 20..63 are cold in GTT.
    for (int m = 0; m < NL; ++m)
        for (int e = 0; e < 20; ++e) in_hbm[(size_t) m * NE + e] = 1;

    // 6a. Two-phase overlap + >=2x repeat priority: step 0 uses <= cap/2 slots, steps 1..2 promote >=2x repeats first!
    {
        g9::NemoOraclePool pool;
        pool.init(/*cap=*/4, NL, NE);
        pool.begin_burst();

        // Step 0: L0={20,21,0,1}, L1={30,31,0,1}, L2={40,41,0,1} (6 cold experts, all cnt=1)
        const int s0[NL * KU] = {
            20, 21, 0, 1,
            30, 31, 0, 1,
            40, 41, 0, 1
        };
        const auto a0 = pool.observe_steps(s0, /*n_keep=*/1, KU, /*step_base=*/0, in_hbm.data(), /*max_new_dma=*/2, /*repeat_only=*/false);
        // Should pick top-rank (k=0) from L0 (20) and L1 (30) immediately (2 slots <= cap/2)
        const bool step0_ok = (a0.size() == 2 &&
                               a0[0].m == 0 && a0[0].e == 20 && a0[0].needs_dma &&
                               a0[1].m == 1 && a0[1].e == 30 && a0[1].needs_dma &&
                               pool.active_count == 2);

        // Step 1: L2={41, 50, 0, 1}, L0={51, 52, 0, 1}, L1={53, 54, 0, 1}
        // Notice (L2, 41) now has count=2 (appeared in step 0 rank 1 AND step 1 rank 0)!
        // With repeat_only=true, ONLY (L2, 41) should be promoted immediately!
        const int s1[NL * KU] = {
            51, 52, 0, 1,
            53, 54, 0, 1,
            41, 50, 0, 1
        };
        const auto a1 = pool.observe_steps(s1, 1, KU, 1, in_hbm.data(), 4, /*repeat_only=*/true);
        const bool step1_ok = (a1.size() == 1 && a1[0].m == 2 && a1[0].e == 41 && a1[0].needs_dma && pool.active_count == 3);

        // Step 2: L1={54, 55, 0, 1} -> (L1, 54) hits count=2 -> takes the 4th slot BEFORE single-appearance step-0 (L2, 40)!
        const int s2[NL * KU] = {
            0, 1, 2, 3,
            54, 55, 0, 1,
            0, 1, 2, 3
        };
        const auto a2 = pool.observe_steps(s2, 1, KU, 2, in_hbm.data(), 4, /*repeat_only=*/true);
        const bool step2_ok = (a2.size() == 1 && a2[0].m == 1 && a2[0].e == 54 && a2[0].needs_dma && pool.active_count == 4);

        // Backfill at end: pool is full (active_count == 4) -> 0 extra actions
        const auto ab = pool.backfill(in_hbm.data());
        check(step0_ok && step1_ok && step2_ok && ab.empty(),
              "two-phase overlap: step-0 takes cap/2 slots, >=2x repeated experts (L2:41, L1:54) win reserved slots ahead of cnt=1");

        // 6b. Persistent zero-copy reuse across bursts!
        pool.clear_active();   // simulates commit_verify / unbind_oracle_slots (tags stay resident!)
        pool.begin_burst();
        // Burst 2 sees (L0, 20) and (L2, 41) again, plus a brand-new cold expert (L0, 60)
        const int b2[NL * KU] = {
            20, 60, 0, 1,
            0,  1,  2, 3,
            41, 0,  1, 2
        };
        const auto a_b2 = pool.observe_steps(b2, 1, KU, 0, in_hbm.data(), 4, /*repeat_only=*/false);
        int reused = 0, dmad = 0;
        bool slots_match = true;
        for (const auto & act : a_b2) {
            if (!act.needs_dma) {
                ++reused;
                if (act.m == 0 && act.e == 20 && act.slot != a0[0].slot) slots_match = false;
                if (act.m == 2 && act.e == 41 && act.slot != a1[0].slot) slots_match = false;
            } else {
                ++dmad;
            }
        }
        check(reused == 2 && dmad == 1 && slots_match && pool.active_count == 3,
              "persistent oracle_pool reuses (L0:20, L2:41) with 0 PCIe DMA (needs_dma=false) and DMAs only new (L0:60)");

        // 6c. Permanent HBM2 promotion skips & recycles slot, and active slots are never evicted
        pool.clear_active();
        in_hbm[(size_t) 0 * NE + 20] = 1;   // (L0, 20) permanently promoted into HBM2!
        const int promoted_slot = a0[0].slot;
        pool.begin_burst();
        // Request (L0, 20) [now in HBM2 -> must be skipped!] and (L0, 61) [new cold -> should recycle promoted_slot!]
        const int b3[NL * KU] = {
            20, 61, 0, 1,
            0,  1,  2, 3,
            0,  1,  2, 3
        };
        const auto a_b3 = pool.observe_steps(b3, 1, KU, 0, in_hbm.data(), 4, /*repeat_only=*/false);
        check(a_b3.size() == 1 && a_b3[0].m == 0 && a_b3[0].e == 61 &&
              a_b3[0].needs_dma && a_b3[0].slot == promoted_slot,
              "permanently promoted expert (L0:20) is skipped and its oracle slot is recycled immediately");
    }

    // 6d. Batch dedup priority ordering: >=2x experts sorted by (count DESC, first_step ASC, rank ASC, layer ASC)
    {
        g9::NemoOraclePool pool;
        pool.init(/*cap=*/3, NL, NE);
        pool.begin_burst();
        // 3 steps in one batch:
        //   (L2, 45) appears in steps 0,1,2 -> count=3, first=0
        //   (L1, 35) appears in steps 0,2   -> count=2, first=0, rank=1
        //   (L0, 25) appears in steps 1,2   -> count=2, first=1, rank=0
        //   (L0, 22) appears in step 0 only -> count=1, first=0, rank=0 (must lose to all three >=2x experts!)
        const int batch[3 * NL * KU] = {
            // step 0
            22, 0,  1, 2,
            0,  35, 1, 2,
            45, 0,  1, 2,
            // step 1
            25, 0,  1, 2,
            0,  1,  2, 3,
            45, 0,  1, 2,
            // step 2
            25, 0,  1, 2,
            0,  35, 1, 2,
            45, 0,  1, 2,
        };
        const auto acts = pool.observe_steps(batch, /*n_keep=*/3, KU, 0, in_hbm.data(), 3, /*repeat_only=*/false);
        check(acts.size() == 3 &&
              acts[0].m == 2 && acts[0].e == 45 &&
              acts[1].m == 1 && acts[1].e == 35 &&
              acts[2].m == 0 && acts[2].e == 25,
              "batch oracle dedup strictly orders count=3 (L2:45) > count=2/first=0 (L1:35) > count=2/first=1 (L0:25) > count=1 (L0:22)");
    }
}

} // namespace

int main() {
    test_suite_ver_grp();
    test_suite_compound_planner();
    test_suite_env_parsing();
    test_suite_hbm_adapt();
    test_suite_ver_graph_fixed_grid();
    test_suite_oracle_pool();
    printf("\n%s (%d failures)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
