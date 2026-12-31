// Standalone C++17 host unit test for Wave 23 Track A: NemoChonk-95B VRAM Model & Context Capacity
// Covers:
//   1. G9_NEMO_IK_Q8: 136-byte aligned NemoIkQ8Row layout, fused LayerNorm + symmetric int8 quantization,
//      edge cases (zero vectors, constant vectors, subnormal underflow, extreme outliers, mixed weights),
//      and top-2048 recall > 99.5% vs FP16 reference over 16,384 random / heavy-tailed / clustered keys.
//   2. G9_NEMO_PF_SLIM: 256-byte-aligned phase-arena sizing invariants (guaranteed >= every phase, zero
//      overlap within any phase, strict VRAM reduction across 1/2/4/8 cards and U=16..2048) + 384 MiB margin.
//   3. G9_NEMO_KV_HOST & G9_NEMO_IK_HOST: HBM2 vs shared host-RAM memory budgets across 64K..1M contexts,
//      kv_rotor 4 GiB 32-bit byte offset guard, non-regression when all flags = 0, and MI25 ExpCache impact.
//
// Build & run on macOS/Linux (no ROCm required):
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror tests/test_nemo_kv_cap.cpp -o /tmp/test_nemo_kv_cap && /tmp/test_nemo_kv_cap

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <numeric>
#include <random>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

static int g_fail = 0;

static void check(bool ok, const std::string & what) {
    printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    fflush(stdout);
    g_fail += !ok;
}

// ---- Exact IEEE-754 binary16 conversion (matches kv_rotor.h kvr_f2h/kvr_h2f and HIP __float2half/__half2float) ----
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

// ---- Mirror of NemoIkQ8Row & device kernels in src/models/nemochonk/nemochonk.hip ----
struct alignas(8) HostIkQ8Row {
    int8_t q[128];
    uint16_t scale[4];
};
static_assert(sizeof(HostIkQ8Row) == 136, "HostIkQ8Row must be 136 bytes");
static_assert(alignof(HostIkQ8Row) == 8, "HostIkQ8Row must be 8-byte aligned");
static_assert(offsetof(HostIkQ8Row, q) == 0, "q at offset 0");
static_assert(offsetof(HostIkQ8Row, scale) == 128, "scale at offset 128");

static void host_ln_ik_f16(const float * x, const float * w, const float * b, float eps, uint16_t * out_f16) {
    float s = 0.0f;
    for (int i = 0; i < 128; ++i) s += x[i];
    const float mean = s * (1.0f / 128.0f);
    float vv = 0.0f;
    for (int i = 0; i < 128; ++i) {
        const float d = x[i] - mean;
        vv = std::fmaf(d, d, vv);
    }
    const float inv = 1.0f / std::sqrt(vv * (1.0f / 128.0f) + eps);
    for (int i = 0; i < 128; ++i) {
        out_f16[i] = f32_to_f16((x[i] - mean) * inv * w[i] + b[i]);
    }
}

static void host_ln_ik_q8(const float * x, const float * w, const float * b, float eps, HostIkQ8Row & dst) {
    float s = 0.0f;
    for (int i = 0; i < 128; ++i) s += x[i];
    const float mean = s * (1.0f / 128.0f);
    float vv = 0.0f;
    for (int i = 0; i < 128; ++i) {
        const float d = x[i] - mean;
        vv = std::fmaf(d, d, vv);
    }
    const float inv = 1.0f / std::sqrt(vv * (1.0f / 128.0f) + eps);

    float y[128];
    for (int i = 0; i < 128; ++i) y[i] = (x[i] - mean) * inv * w[i] + b[i];

    for (int g = 0; g < 4; ++g) {
        float max_abs = 0.0f;
        for (int j = 0; j < 32; ++j) max_abs = std::fmax(max_abs, std::fabs(y[g * 32 + j]));
        const uint16_t h_scale = f32_to_f16(std::fmin(max_abs * (1.0f / 127.0f), 65504.0f));
        const float f_scale = f16_to_f32(h_scale);
        const float inv_s = (f_scale > 0.0f) ? (1.0f / f_scale) : 0.0f;
        dst.scale[g] = h_scale;
        for (int j = 0; j < 32; ++j) {
            const int idx = g * 32 + j;
            const int qi = (f_scale > 0.0f) ? (int) std::fmin(std::fmax(std::rintf(y[idx] * inv_s), -127.0f), 127.0f) : 0;
            dst.q[idx] = (int8_t) qi;
        }
    }
}

static float host_idx_score_f16(const float iq[4][128], const float iw[4], const uint16_t * ik) {
    float tot = 0.0f;
    for (int h = 0; h < 4; ++h) {
        float d = 0.0f;
        for (int i = 0; i < 128; ++i) {
            d += iq[h][i] * f16_to_f32(ik[i]);
        }
        if (d > 0.0f) tot = std::fmaf(iw[h], d, tot);
    }
    return tot;
}

static float host_idx_score_q8(const float iq[4][128], const float iw[4], const HostIkQ8Row & row) {
    float tot = 0.0f;
    for (int h = 0; h < 4; ++h) {
        float d = 0.0f;
        for (int lane = 0; lane < 64; ++lane) {
            const uint16_t packed = (uint16_t) ((uint8_t) row.q[2 * lane] | ((uint16_t) (uint8_t) row.q[2 * lane + 1] << 8));
            const float sc = f16_to_f32(row.scale[lane >> 4]);
            const float k0 = (float) (int8_t) (packed & 0xFFu) * sc;
            const float k1 = (float) (int8_t) (packed >> 8) * sc;
            d += std::fmaf(iq[h][2 * lane], k0, iq[h][2 * lane + 1] * k1);
        }
        if (d > 0.0f) tot = std::fmaf(iw[h], d, tot);
    }
    return tot;
}

static double topk_recall(const std::vector<float> & ref_scores, const std::vector<float> & q8_scores, int K) {
    const int N = (int) ref_scores.size();
    std::vector<int> ref_idx(N), q8_idx(N);
    std::iota(ref_idx.begin(), ref_idx.end(), 0);
    std::iota(q8_idx.begin(), q8_idx.end(), 0);
    auto cmp_ref = [&](int a, int b) {
        return ref_scores[(size_t) a] != ref_scores[(size_t) b] ? ref_scores[(size_t) a] > ref_scores[(size_t) b] : a < b;
    };
    auto cmp_q8 = [&](int a, int b) {
        return q8_scores[(size_t) a] != q8_scores[(size_t) b] ? q8_scores[(size_t) a] > q8_scores[(size_t) b] : a < b;
    };
    std::nth_element(ref_idx.begin(), ref_idx.begin() + K, ref_idx.end(), cmp_ref);
    std::nth_element(q8_idx.begin(), q8_idx.begin() + K, q8_idx.end(), cmp_q8);
    std::unordered_set<int> ref_set(ref_idx.begin(), ref_idx.begin() + K);
    int hits = 0;
    for (int i = 0; i < K; ++i) {
        if (ref_set.count(q8_idx[(size_t) i])) ++hits;
    }
    return (double) hits / (double) K;
}

static void test_ik_q8_edges() {
    printf("ik_q8 layout & edge cases\n");
    check(f32_to_f16(1.0f) == 0x3c00u && f16_to_f32(0x3c00u) == 1.0f &&
          f32_to_f16(65504.0f) == 0x7bffu && f16_to_f32(0x7bffu) == 65504.0f &&
          f32_to_f16(1.0f / 16384.0f) == 0x0400u && f16_to_f32(0x0400u) == (1.0f / 16384.0f),
          "IEEE-754 f16 conversion exact for 1.0, 65504.0, 2^-14");
    check(sizeof(HostIkQ8Row) == 136 && alignof(HostIkQ8Row) == 8, "NemoIkQ8Row is 136 bytes, 8-byte aligned (1.88x smaller than 256 B f16)");

    float w[128], b[128], x[128];
    for (int i = 0; i < 128; ++i) { w[i] = 1.0f; b[i] = 0.0f; }
    float iq[4][128], iw[4] = {0.5f, 0.3f, 0.2f, 0.4f};
    for (int h = 0; h < 4; ++h)
        for (int i = 0; i < 128; ++i) iq[h][i] = (float) ((i + h) % 7 - 3) * 0.25f;

    // 1. Exact zero vector
    std::fill(x, x + 128, 0.0f);
    HostIkQ8Row row{};
    row.scale[0] = row.scale[1] = row.scale[2] = row.scale[3] = 0xDEADu;
    host_ln_ik_q8(x, w, b, 1e-6f, row);
    bool all_zero = true;
    for (int g = 0; g < 4; ++g) all_zero = all_zero && (row.scale[g] == 0);
    for (int i = 0; i < 128; ++i) all_zero = all_zero && (row.q[i] == 0);
    const float sc_zero = host_idx_score_q8(iq, iw, row);
    check(all_zero && sc_zero == 0.0f && std::isfinite(sc_zero), "zero vector -> scale[0..3]=0, q=0, score=0");

    // 2. Tiny subnormal values (scale underflows fp16 to 0)
    for (int i = 0; i < 128; ++i) { w[i] = 1e-7f; b[i] = 0.0f; x[i] = (float) (i - 64); }
    host_ln_ik_q8(x, w, b, 1e-6f, row);
    const float sc_tiny = host_idx_score_q8(iq, iw, row);
    check(row.scale[0] == 0 && row.scale[1] == 0 && row.scale[2] == 0 && row.scale[3] == 0 &&
          std::isfinite(sc_tiny) && sc_tiny == 0.0f, "tiny subnormal underflow -> safe 0 guard (no NaN/Inf)");

    // 3. Huge outlier scale (clamped at 65504.0f so fp16 scale stays finite)
    for (int i = 0; i < 128; ++i) { w[i] = 1e7f; b[i] = 0.0f; x[i] = (i == 0) ? 100.0f : -1.0f; }
    host_ln_ik_q8(x, w, b, 1e-6f, row);
    const float sc_huge = host_idx_score_q8(iq, iw, row);
    check(std::isfinite(f16_to_f32(row.scale[0])) && f16_to_f32(row.scale[0]) == 65504.0f && std::isfinite(sc_huge),
          "huge outlier clamped to fp16 max 65504 (no Inf/NaN)");

    // 4. Constant input with non-zero bias
    for (int i = 0; i < 128; ++i) { w[i] = 1.0f; b[i] = (float) (i - 64) * 0.05f; x[i] = 42.0f; }
    uint16_t ref_f16[128];
    host_ln_ik_f16(x, w, b, 1e-6f, ref_f16);
    host_ln_ik_q8(x, w, b, 1e-6f, row);
    const float s_ref = host_idx_score_f16(iq, iw, ref_f16);
    const float s_q8 = host_idx_score_q8(iq, iw, row);
    check(std::isfinite(s_q8) && std::fabs(s_q8 - s_ref) <= 0.05f * (std::fabs(s_ref) + 1.0f),
          "constant input + bias matches fp16 reference");
}

static void test_ik_q8_recall() {
    printf("ik_q8 top-2048 recall over 16K keys\n");
    constexpr int N_KEYS = 16384;
    constexpr int TOPK = 2048;
    constexpr float EPS = 1e-6f;

    std::mt19937 rng(20260417u);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::uniform_real_distribution<float> unif(0.0f, 1.0f);

    float ln_w[128], ln_b[128];
    for (int i = 0; i < 128; ++i) {
        ln_w[i] = 0.8f + 0.4f * unif(rng);
        ln_b[i] = 0.1f * norm(rng);
    }

    auto run_dist = [&](const char * label, int mode, bool mixed_sign_iw, double min_avg, double min_single) {
        std::vector<uint16_t> keys_f16((size_t) N_KEYS * 128);
        std::vector<HostIkQ8Row> keys_q8((size_t) N_KEYS);

        // Low-rank cluster centroids for mode == 2 (64 topic clusters of 256 tokens each)
        float centers[64][128];
        for (int c = 0; c < 64; ++c)
            for (int i = 0; i < 128; ++i) centers[c][i] = norm(rng);

        float x[128];
        for (int t = 0; t < N_KEYS; ++t) {
            if (t == 0 || t == 777) {
                // Inject exact zero rows
                std::fill(x, x + 128, 0.0f);
            } else if (mode == 0) {
                // Pure Gaussian + occasional single-channel outlier
                for (int i = 0; i < 128; ++i) x[i] = norm(rng);
                if (t % 128 == 1) x[t % 128] *= 18.0f;
            } else if (mode == 1) {
                // Heavy-tailed Student-t(df=5) + random spike outliers
                for (int i = 0; i < 128; ++i) {
                    const float z = norm(rng);
                    float chi2 = 0.0f;
                    for (int k = 0; k < 5; ++k) { const float g = norm(rng); chi2 += g * g; }
                    x[i] = z / std::sqrt(chi2 * 0.2f);
                }
                if (t % 32 == 3) {
                    x[0] += 8.0f * (norm(rng) > 0 ? 1.0f : -1.0f);
                    x[63] -= 8.0f;
                }
            } else {
                // Clustered realistic token embeddings (64 topic clusters) + outliers
                const int cid = t % 64;
                for (int i = 0; i < 128; ++i) x[i] = 1.5f * centers[cid][i] + 0.6f * norm(rng);
                if (t % 64 == 5) x[17] *= 14.0f;
            }
            host_ln_ik_f16(x, ln_w, ln_b, EPS, keys_f16.data() + (size_t) t * 128);
            host_ln_ik_q8(x, ln_w, ln_b, EPS, keys_q8[(size_t) t]);
        }

        double min_recall = 1.0, sum_recall = 0.0;
        double max_rel_err = 0.0;
        constexpr int N_Q = 16;
        std::vector<float> s_ref(N_KEYS), s_q8(N_KEYS);
        for (int q = 0; q < N_Q; ++q) {
            float iq[4][128], iw[4];
            for (int h = 0; h < 4; ++h) {
                for (int i = 0; i < 128; ++i) iq[h][i] = norm(rng) * 0.5f;
                if (mixed_sign_iw) iw[h] = (h == 0) ? 1.0f : (norm(rng) * 0.35f);
                else               iw[h] = 0.25f + unif(rng);
            }
            double sum_abs_ref = 0.0, sum_abs_diff = 0.0;
            for (int t = 0; t < N_KEYS; ++t) {
                const float r = host_idx_score_f16(iq, iw, keys_f16.data() + (size_t) t * 128);
                const float a = host_idx_score_q8(iq, iw, keys_q8[(size_t) t]);
                s_ref[(size_t) t] = r;
                s_q8[(size_t) t] = a;
                sum_abs_ref += std::fabs(r);
                sum_abs_diff += std::fabs(a - r);
            }
            const double rec = topk_recall(s_ref, s_q8, TOPK);
            min_recall = std::min(min_recall, rec);
            sum_recall += rec;
            max_rel_err = std::max(max_rel_err, sum_abs_ref > 0.0 ? sum_abs_diff / sum_abs_ref : 0.0);
        }
        const double avg_recall = sum_recall / (double) N_Q;
        char msg[256];
        std::snprintf(msg, sizeof(msg), "%s: top-%d recall avg=%.3f%% min=%.3f%% (req >%.1f%%), rel L1 err=%.4f%%",
                      label, TOPK, avg_recall * 100.0, min_recall * 100.0, min_avg * 100.0, max_rel_err * 100.0);
        check(avg_recall > min_avg && min_recall > min_single && max_rel_err < 0.01, msg);
    };

    run_dist("Gaussian + outliers + zeros", 0, false, 0.995, 0.990);
    run_dist("Heavy-tailed Student-t + spikes + zeros", 1, false, 0.995, 0.990);
    run_dist("Clustered 64-topic + outliers + zeros", 2, false, 0.995, 0.990);
    run_dist("Mixed-sign iw + heavy-tailed keys", 1, true, 0.995, 0.990);
}

// ---- Mirror of G9_NEMO_PF_SLIM phase-arena planner ----
static constexpr size_t align256(size_t n) { return (n + 255u) & ~(size_t) 255u; }

struct PhaseSpan {
    const char * name;
    size_t off;
    size_t len;
};

struct PfArenaResult {
    size_t gdp_bytes = 0;
    size_t mqa_bytes = 0;
    size_t moe_bytes = 0;
    size_t dns_bytes = 0;
    size_t out_h_max = 0;
    size_t arena_bytes = 0;
    size_t unaliased_bytes = 0;
    bool all_aligned = true;
    bool no_overlap = true;
    bool all_in_bounds = true;
};

static bool verify_phase_spans(const std::vector<PhaseSpan> & spans, size_t arena_bytes, bool & aligned_ok, bool & bounds_ok) {
    std::vector<PhaseSpan> active;
    for (const auto & s : spans) {
        if (s.len == 0) continue;
        if ((s.off & 255u) != 0) aligned_ok = false;
        if (s.off + s.len > arena_bytes) bounds_ok = false;
        active.push_back(s);
    }
    std::sort(active.begin(), active.end(), [](const PhaseSpan & a, const PhaseSpan & b) {
        return a.off != b.off ? a.off < b.off : a.len < b.len;
    });
    for (size_t i = 1; i < active.size(); ++i) {
        if (active[i - 1].off + active[i - 1].len > active[i].off) return false;
    }
    return true;
}

static PfArenaResult plan_pf_slim(int n_cards, int U, int VX, bool pf_f16, bool pf_x16, bool pf_gdp, bool mqa_v2, bool kv_low, bool has_mtp) {
    // NemoChonk-95B architecture constants
    const int n_embd = 3072;
    const int ssm_groups = 24, ssm_state = 128, ssm_inner = 1536, ssm_householder = 3;
    const int n_head = 16, head_dim = 256, idx_heads = 4, idx_dim = 128, idx_topk = 2048;
    const int n_expert = 512, n_expert_used = 10, moe_latent = 768, ff_full = 4096, dense_ff_full = 12288;
    const int MTP_COLS = 16;

    const int ff_loc = ff_full / n_cards;
    const int gdp_h_loc = ssm_groups / n_cards;
    const int gdp_inner_loc = ssm_inner / n_cards;
    const int conv_dim_loc = (ssm_groups * (ssm_state + ssm_householder * (ssm_state + ssm_inner / ssm_groups))) / n_cards;
    const int attn_h_loc = n_head / n_cards;
    const int max_k = std::max({n_embd, ff_loc, dense_ff_full / n_cards});

    const int U_f32 = pf_f16 ? VX : U;
    const int U_gdp = (pf_f16 && pf_gdp) ? VX : U;
    const int U_mqa = (pf_f16 && mqa_v2 && !kv_low) ? std::max(VX, has_mtp ? MTP_COLS : 1) : U;
    const bool need_pf_h = pf_f16 || pf_x16;

    const int dq_l = gdp_h_loc * ssm_state;
    const int dk_l = dq_l * ssm_householder;
    const int dv_l = gdp_inner_loc * ssm_householder;
    const int pf_out_w = std::max({
        conv_dim_loc + gdp_inner_loc,
        attn_h_loc * head_dim + 2 * head_dim + idx_dim,
        max_k, n_embd
    });

    const size_t sz_pf_q          = (size_t) U_gdp * dq_l * sizeof(float);
    const size_t sz_pf_k          = (size_t) U_gdp * dk_l * sizeof(float);
    const size_t sz_pf_v          = (size_t) U_gdp * dv_l * sizeof(float);
    const size_t sz_pf_mixed      = (size_t) U * conv_dim_loc * sizeof(float);
    const size_t sz_pf_gate       = (size_t) U_gdp * gdp_inner_loc * sizeof(float);
    const size_t sz_pf_alpha      = (size_t) U * gdp_h_loc * sizeof(float);
    const size_t sz_pf_beta       = (size_t) U * gdp_h_loc * ssm_householder * sizeof(float);
    const size_t sz_pf_gdp_out    = (size_t) U * gdp_inner_loc * sizeof(float);
    const size_t sz_pf_ab_h       = need_pf_h ? (size_t) U * 4 * gdp_h_loc * 2 : 0;
    const size_t sz_pf_gdp_out_h  = need_pf_h ? (size_t) U * gdp_inner_loc * 2 : 0;
    const size_t sz_pf_out_h_gdp  = need_pf_h ? (size_t) U * (conv_dim_loc + gdp_inner_loc) * 2 : 0;

    const size_t sz_pf_aq         = (size_t) U_mqa * attn_h_loc * head_dim * sizeof(float);
    const size_t sz_pf_ak         = (size_t) U_mqa * head_dim * sizeof(float);
    const size_t sz_pf_av         = (size_t) U_mqa * head_dim * sizeof(float);
    const size_t sz_pf_aout       = (size_t) U_mqa * attn_h_loc * head_dim * sizeof(float);
    const size_t sz_pf_ik         = (size_t) U * idx_dim * sizeof(float);
    const size_t sz_pf_qn         = (size_t) U * n_embd * sizeof(float);
    const size_t sz_pf_iq         = (size_t) U * idx_heads * idx_dim * sizeof(float);
    const size_t sz_pf_iw         = (size_t) U * idx_heads * sizeof(float);
    const size_t sz_pf_topk_all   = (size_t) U * idx_topk * sizeof(int);
    const size_t sz_pf_aout_h     = need_pf_h ? (size_t) U * attn_h_loc * head_dim * 2 : 0;
    const size_t sz_pf_out_h_mqa  = need_pf_h ? (size_t) U * (attn_h_loc * head_dim + 2 * head_dim + idx_dim) * 2 : 0;

    const size_t sz_pf_rlogits    = (size_t) U_f32 * n_expert * sizeof(float);
    const size_t sz_pf_lat_in     = (size_t) U_f32 * moe_latent * sizeof(float);
    const size_t sz_pf_moe_h      = pf_f16
        ? std::max((size_t) U * n_expert_used * ff_loc * 2, (size_t) VX * n_expert_used * ff_loc * 4)
        : (size_t) U * n_expert_used * ff_loc * 4;
    const size_t sz_pf_moe_part   = (size_t) U * n_expert_used * moe_latent * sizeof(float);
    const size_t sz_pf_lat_sum    = (size_t) U * moe_latent * sizeof(float);
    const size_t sz_pf_lat_norm   = (size_t) U_f32 * moe_latent * sizeof(float);
    const size_t sz_pf_sh_h       = (size_t) U_f32 * ff_loc * sizeof(float);
    const size_t sz_pf_sh_out     = (size_t) U_f32 * n_embd * sizeof(float);
    const size_t sz_pf_lat_up     = (size_t) U_f32 * n_embd * sizeof(float);
    const size_t sz_pf_rlogits_h  = need_pf_h ? (size_t) U * n_expert * 2 : 0;
    const size_t sz_pf_lat_in_h   = need_pf_h ? (size_t) U * moe_latent * 2 : 0;
    const size_t sz_pf_lat_sum_h  = need_pf_h ? (size_t) U * moe_latent * 2 : 0;
    const size_t sz_pf_lat_norm_h = need_pf_h ? (size_t) U * moe_latent * 2 : 0;
    const size_t sz_pf_sh_out_h   = need_pf_h ? (size_t) U * n_embd * 2 : 0;
    const size_t sz_pf_lat_up_h   = need_pf_h ? (size_t) U * n_embd * 2 : 0;
    const size_t sz_pf_out_h_moe  = need_pf_h ? (size_t) U * ff_loc * 2 : 0;

    const size_t sz_pf_dense_h    = (size_t) U_f32 * max_k * sizeof(float);
    const size_t sz_pf_out_h_dns  = need_pf_h ? (size_t) U * max_k * 2 : 0;
    const size_t sz_pf_out_h_max  = need_pf_h ? (size_t) U * pf_out_w * 2 : 0;

    auto layout = [](std::initializer_list<std::pair<const char *, size_t>> items, std::vector<PhaseSpan> & spans) -> size_t {
        size_t off = 0;
        for (const auto & it : items) {
            if (it.second) spans.push_back({it.first, off, it.second});
            off += align256(it.second);
        }
        return off;
    };

    std::vector<PhaseSpan> gdp_s, mqa_s, moe_s, dns_s;
    PfArenaResult r;
    r.gdp_bytes = layout({
        {"pf_out_h", sz_pf_out_h_gdp}, {"pf_q", sz_pf_q}, {"pf_k", sz_pf_k}, {"pf_v", sz_pf_v},
        {"pf_mixed", sz_pf_mixed}, {"pf_gate", sz_pf_gate}, {"pf_alpha", sz_pf_alpha}, {"pf_beta", sz_pf_beta},
        {"pf_gdp_out", sz_pf_gdp_out}, {"pf_ab_h", sz_pf_ab_h}, {"pf_gdp_out_h", sz_pf_gdp_out_h}
    }, gdp_s);
    r.mqa_bytes = layout({
        {"pf_out_h", sz_pf_out_h_mqa}, {"pf_aq", sz_pf_aq}, {"pf_ak", sz_pf_ak}, {"pf_av", sz_pf_av},
        {"pf_aout", sz_pf_aout}, {"pf_ik", sz_pf_ik}, {"pf_qn", sz_pf_qn}, {"pf_iq", sz_pf_iq},
        {"pf_iw", sz_pf_iw}, {"pf_topk_all", sz_pf_topk_all}, {"pf_aout_h", sz_pf_aout_h}
    }, mqa_s);
    r.moe_bytes = layout({
        {"pf_out_h", sz_pf_out_h_moe}, {"pf_rlogits", sz_pf_rlogits}, {"pf_lat_in", sz_pf_lat_in},
        {"pf_moe_h", sz_pf_moe_h}, {"pf_moe_part", sz_pf_moe_part}, {"pf_lat_sum", sz_pf_lat_sum},
        {"pf_lat_norm", sz_pf_lat_norm}, {"pf_sh_h", sz_pf_sh_h}, {"pf_sh_out", sz_pf_sh_out},
        {"pf_lat_up", sz_pf_lat_up}, {"pf_rlogits_h", sz_pf_rlogits_h}, {"pf_lat_in_h", sz_pf_lat_in_h},
        {"pf_lat_sum_h", sz_pf_lat_sum_h}, {"pf_lat_norm_h", sz_pf_lat_norm_h}, {"pf_sh_out_h", sz_pf_sh_out_h},
        {"pf_lat_up_h", sz_pf_lat_up_h}
    }, moe_s);
    r.dns_bytes = layout({{"pf_out_h", sz_pf_out_h_dns}, {"pf_dense_h", sz_pf_dense_h}}, dns_s);
    r.out_h_max = sz_pf_out_h_max;
    r.arena_bytes = std::max({r.gdp_bytes, r.mqa_bytes, r.moe_bytes, r.dns_bytes, align256(sz_pf_out_h_max)});
    r.unaliased_bytes = sz_pf_out_h_max +
        sz_pf_q + sz_pf_k + sz_pf_v + sz_pf_mixed + sz_pf_gate + sz_pf_alpha + sz_pf_beta + sz_pf_gdp_out + sz_pf_ab_h + sz_pf_gdp_out_h +
        sz_pf_aq + sz_pf_ak + sz_pf_av + sz_pf_aout + sz_pf_ik + sz_pf_qn + sz_pf_iq + sz_pf_iw + sz_pf_topk_all + sz_pf_aout_h +
        sz_pf_rlogits + sz_pf_lat_in + sz_pf_moe_h + sz_pf_moe_part + sz_pf_lat_sum + sz_pf_lat_norm + sz_pf_sh_h + sz_pf_sh_out + sz_pf_lat_up +
        sz_pf_rlogits_h + sz_pf_lat_in_h + sz_pf_lat_sum_h + sz_pf_lat_norm_h + sz_pf_sh_out_h + sz_pf_lat_up_h +
        sz_pf_dense_h;

    r.no_overlap &= verify_phase_spans(gdp_s, r.arena_bytes, r.all_aligned, r.all_in_bounds);
    r.no_overlap &= verify_phase_spans(mqa_s, r.arena_bytes, r.all_aligned, r.all_in_bounds);
    r.no_overlap &= verify_phase_spans(moe_s, r.arena_bytes, r.all_aligned, r.all_in_bounds);
    r.no_overlap &= verify_phase_spans(dns_s, r.arena_bytes, r.all_aligned, r.all_in_bounds);
    return r;
}

static void test_pf_slim_invariants() {
    printf("pf_slim phase-arena invariants\n");
    int n_cases = 0;
    bool all_ok = true;
    for (int nc : {1, 2, 4, 8}) {
        for (int U : {16, 128, 512, 1024, 2048}) {
            for (int f16 = 0; f16 <= 1; ++f16) {
                for (int x16 = 0; x16 <= 1; ++x16) {
                    for (int gdp = 0; gdp <= 1; ++gdp) {
                        for (int kv_low = 0; kv_low <= 1; ++kv_low) {
                            const PfArenaResult r = plan_pf_slim(nc, U, 16, f16 != 0, x16 != 0, gdp != 0, true, kv_low != 0, true);
                            const bool ge = r.arena_bytes >= r.gdp_bytes && r.arena_bytes >= r.mqa_bytes &&
                                            r.arena_bytes >= r.moe_bytes && r.arena_bytes >= r.dns_bytes &&
                                            r.arena_bytes >= r.out_h_max;
                            const bool smaller = r.arena_bytes <= r.unaliased_bytes;
                            if (!ge || !r.all_aligned || !r.no_overlap || !r.all_in_bounds || !smaller) all_ok = false;
                            ++n_cases;
                        }
                    }
                }
            }
        }
    }
    check(all_ok && n_cases == 320, "all 320 phase-arena configs: >= every phase, 256B aligned, 0 overlap, <= unaliased");

    // Concrete MI25 2-card check (U=512, rotor4, pf_f16=true)
    const PfArenaResult mi25_r4 = plan_pf_slim(2, 512, 16, true, true, true, true, true, true);
    const double M = 1.0 / (1 << 20);
    const double scr_saved = (double) (mi25_r4.unaliased_bytes - mi25_r4.arena_bytes) * M;
    const double mgn_saved = (double) ((640ULL - 384ULL) << 20) * M;
    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "2xMI25 U=512 rotor4 pf_f16=1: arena=%.1f MiB (unaliased=%.1f, saved=%.1f MiB) + margin=%.1f MiB = %.1f MiB/card reclaimed",
                  mi25_r4.arena_bytes * M, mi25_r4.unaliased_bytes * M, scr_saved, mgn_saved, scr_saved + mgn_saved);
    check(scr_saved > 45.0 && (scr_saved + mgn_saved) > 300.0, msg);

    const PfArenaResult mi25_f32 = plan_pf_slim(2, 512, 16, false, false, true, true, true, true);
    const double f32_saved = (double) (mi25_f32.unaliased_bytes - mi25_f32.arena_bytes) * M;
    std::snprintf(msg, sizeof(msg),
                  "2xMI25 U=512 rotor4 pf_f16=0: arena=%.1f MiB (unaliased=%.1f, saved=%.1f MiB)",
                  mi25_f32.arena_bytes * M, mi25_f32.unaliased_bytes * M, f32_saved);
    check(f32_saved > 60.0, msg);
}

// ---- Memory budget formulas across 64K..1M contexts ----
enum class KvKind { F16, Q8_0, ROTOR4 };

static constexpr size_t kv_row_bytes(KvKind k, int hd) {
    return k == KvKind::F16 ? (size_t) hd * 2 : (size_t) (k == KvKind::Q8_0 ? hd : hd / 2) + (size_t) (hd / 64) * 4;
}

static constexpr size_t mx4_bytes(int K, int N) {
    return (size_t) (N / 64) * (size_t) (K / 128) * (17u * 256u);
}

struct Budget {
    size_t kv_hbm_per_card = 0;
    size_t kv_win_hbm_per_card = 0;
    size_t ik_hbm_per_card = 0;
    size_t kv_host_shared = 0;
    size_t ik_host_shared = 0;
    size_t kv_layer_bytes = 0;
    bool kv_rotor_32bit_ok = true;
};

static Budget compute_nemo_budget(int n_ctx, KvKind kv, bool has_mtp, bool kv_host, bool ik_q8, bool ik_host) {
    constexpr int n_attn = 8, head_dim = 256, idx_dim = 128;
    constexpr int n_sink = 8, n_ring = 96;
    const size_t n_layers = (size_t) n_attn + (has_mtp ? 1u : 0u);
    const size_t kv_rb = kv_row_bytes(kv, head_dim);
    const size_t kv_layer = (size_t) n_ctx * kv_rb;
    const size_t kv_all = n_layers * 2u * kv_layer;
    const size_t win_all = (kv == KvKind::F16) ? 0u : (n_layers * 2u * (size_t) (n_sink + n_ring) * (size_t) head_dim * 2u);
    const size_t ik_rb = ik_q8 ? sizeof(HostIkQ8Row) : (size_t) idx_dim * 2u;
    const size_t ik_all = n_layers * (size_t) n_ctx * ik_rb;

    Budget b;
    b.kv_layer_bytes = kv_layer;
    b.kv_rotor_32bit_ok = (kv == KvKind::F16) || (kv_layer < (1ULL << 32));
    b.kv_win_hbm_per_card = win_all;
    b.kv_hbm_per_card = (kv_host ? 0u : kv_all) + win_all;
    b.ik_hbm_per_card = ik_host ? 0u : ik_all;
    b.kv_host_shared = kv_host ? kv_all : 0u;
    b.ik_host_shared = ik_host ? ik_all : 0u;
    return b;
}

static void test_memory_budgets() {
    printf("host/HBM2 memory budget formulas (64K..1M ctx)\n");
    constexpr double MiB = 1.0 / (1 << 20);
    constexpr double GiB = 1.0 / (1ULL << 30);

    // Verify 32-bit offset guard boundary for kv_rotor_attn_decode
    check(compute_nemo_budget(1048576, KvKind::ROTOR4, true, true, true, true).kv_rotor_32bit_ok,
          "1M ctx rotor4: kv_layer=144 MiB < 4 GiB 32-bit limit");
    check(compute_nemo_budget(1048576, KvKind::Q8_0, true, true, true, true).kv_rotor_32bit_ok,
          "1M ctx q8_0: kv_layer=272 MiB < 4 GiB 32-bit limit");
    check(!compute_nemo_budget(30000000, KvKind::ROTOR4, false, true, false, false).kv_rotor_32bit_ok,
          "30M ctx rotor4: kv_layer=4119 MiB >= 4 GiB caught by guard");
    check(compute_nemo_budget(10485760, KvKind::F16, false, true, false, false).kv_rotor_32bit_ok,
          "10M ctx f16: k_nemo_mqa* uses 64-bit size_t offsets (not gated by kv_rotor 32-bit limit)");

    // Non-regression: all flags off -> 0 shared host RAM, exact baseline HBM2
    for (int ctx : {65536, 131072, 262144, 524288, 1048576}) {
        const Budget base_r4 = compute_nemo_budget(ctx, KvKind::ROTOR4, true, false, false, false);
        const Budget ik8_hbm = compute_nemo_budget(ctx, KvKind::ROTOR4, true, false, true, false);
        const Budget host_all = compute_nemo_budget(ctx, KvKind::ROTOR4, true, true, true, true);
        const Budget host_f16 = compute_nemo_budget(ctx, KvKind::F16, true, true, false, true);

        const bool nr_ok = (base_r4.kv_host_shared == 0 && base_r4.ik_host_shared == 0 &&
                            base_r4.kv_hbm_per_card > 0 && base_r4.ik_hbm_per_card > 0);
        const double ik_ratio = (double) base_r4.ik_hbm_per_card / (double) ik8_hbm.ik_hbm_per_card;
        const bool ik_ok = std::fabs(ik_ratio - (256.0 / 136.0)) < 1e-9;
        const bool host_ok = (host_all.kv_hbm_per_card == host_all.kv_win_hbm_per_card &&
                              host_all.ik_hbm_per_card == 0 &&
                              host_f16.kv_hbm_per_card == 0 &&
                              host_f16.ik_hbm_per_card == 0 &&
                              host_all.kv_host_shared == base_r4.kv_hbm_per_card - base_r4.kv_win_hbm_per_card &&
                              host_all.ik_host_shared == ik8_hbm.ik_hbm_per_card);
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "ctx=%7d (8+MTP): rotor4 base=%.1f+%.1f MiB HBM2 -> ik_q8 saves %.1f MiB, kv+ik host leaves %.2f MiB HBM2 (%.2f GiB shared host)",
                      ctx, base_r4.kv_hbm_per_card * MiB, base_r4.ik_hbm_per_card * MiB,
                      (base_r4.ik_hbm_per_card - ik8_hbm.ik_hbm_per_card) * MiB,
                      (host_all.kv_hbm_per_card + host_all.ik_hbm_per_card) * MiB,
                      (host_all.kv_host_shared + host_all.ik_host_shared) * GiB);
        check(nr_ok && ik_ok && host_ok, msg);
    }

    // Verify 1M ctx HBM2 ExpCache residency recovery on 2x MI25 (39 trunk + 1 MTP = 40 MoE layers, 512 experts/layer)
    const size_t slab_b = mx4_bytes(768, 2048) + mx4_bytes(2048, 768);   // 1,671,168 B/expert/card
    const size_t one_exp_all_layers = 40u * slab_b;                      // 66,846,720 B (~63.75 MiB/card per +1 expert/layer)
    const Budget b1m_base = compute_nemo_budget(1048576, KvKind::ROTOR4, true, false, false, false);
    const Budget b1m_full = compute_nemo_budget(1048576, KvKind::ROTOR4, true, true, true, true);
    const PfArenaResult pf1m = plan_pf_slim(2, 512, 16, true, true, true, true, true, true);
    const size_t hbm_reclaimed =
        (b1m_base.kv_hbm_per_card - b1m_full.kv_hbm_per_card) +
        (b1m_base.ik_hbm_per_card - b1m_full.ik_hbm_per_card) +
        (pf1m.unaliased_bytes - pf1m.arena_bytes) +
        ((640ULL - 384ULL) << 20);
    const int extra_exp_per_layer = (int) (hbm_reclaimed / one_exp_all_layers);
    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "1M ctx 2xMI25 (rotor4+MTP): total HBM2 reclaimed = %.2f GiB/card -> +%d experts/layer across 40 MoE layers (+%.1f%% residency)",
                  hbm_reclaimed * GiB, extra_exp_per_layer, 100.0 * (double) extra_exp_per_layer / 512.0);
    check(slab_b == 1671168u && hbm_reclaimed > (5ULL << 30) && extra_exp_per_layer >= 80, msg);
}

} // namespace

int main() {
    printf("=== test_nemo_kv_cap (Wave 23 Track A) ===\n");
    test_ik_q8_edges();
    test_ik_q8_recall();
    test_pf_slim_invariants();
    test_memory_budgets();
    printf("=== %s (%d failures) ===\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
