// Standalone unit & microbenchmark test for Track 5 MoE expert offload subsystems:
//   1. ExpCacheCfg env parsing (G9_EXP_ASYNC, G9_EXP_LOOKAHEAD, G9_EXP_LOOKAHEAD_SLOTS, G9_CPU_TIER)
//   2. CpuExpTier MXFP4 (MX4 repacked layout): numerical parity vs GPU pk_vperm reference, 1-col & 8-col union,
//      pinned mailbox async dispatch, zero-sync all-hit fast path, and host RAM throughput (GB/s)
//   3. CpuExpTier Q4_K / Q5_K / Q6_K (v4 layout): numerical parity vs GPU q8_1 reference, 1-col & 8-col union,
//      mailbox async dispatch, and throughput (GB/s)
//   4. ExpTransitionPredictor: online cross-layer Markov routing hit-rate lift & regime-shift adaptation
//   5. ExpLayerMajorPlan: multi-chunk cold-expert DMA transfer reduction & NEMO_STAGE_RESERVE budget enforcement
//   6. ExpCache Async DMA Swap Stream safety, fixed DevMat::exps graph invariance, & multi-card lockstep (GPU)
//   7. ExpLookahead prefetch queue enqueue / bind / release integrity (GPU)
//
// CPU-only standalone build (no ROCm):
//   clang++ -std=c++17 -O3 -Wall -Wextra -DG9_EXP_OFFLOAD_CPU_ONLY -Isrc/core -Ithird_party/llama.cpp/ggml/include \
//       tools/g9-exp-offload-test.cpp src/core/exp_offload_cpu.cpp src/core/repack.cpp -o g9-exp-offload-test
#include "exp_cache_plan.h"
#include "exp_offload_cpu.h"
#include "repack.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#ifndef G9_EXP_OFFLOAD_CPU_ONLY
#include "exp_cache.h"
#include "ggml.h"
#include "gguf.h"
#endif

using namespace g9;

static int g_fail = 0;

static void check(bool ok, const std::string & what) {
    printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    fflush(stdout);
    if (!ok) ++g_fail;
}

static double sec_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// ============================================================================
// Independent scalar reference oracles (matching GPU nemochonk.hip & vecdotq.cuh)
// ============================================================================

static float ref_e2m1(uint8_t nib) {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0x0F];
}

// Independent raw block_mxfp4 matvec reference (simulating either fp32 or GPU fp16 pk_vperm dot32).
static void ref_mxfp4_raw_mv(const uint8_t * raw_mat, int K, int N, const float * x, float * out, bool sim_gpu_f16) {
    const int nb = K / 32;
    const size_t rb = (size_t) nb * 17;
    std::vector<float> xf(x, x + K);
    if (sim_gpu_f16) {
        for (int i = 0; i < K; ++i) xf[(size_t) i] = cpu_fp16_to_fp32(cpu_fp32_to_fp16(x[i]));
    }
    for (int r = 0; r < N; ++r) {
        const uint8_t * row = raw_mat + (size_t) r * rb;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = row + (size_t) b * 17;
            const float sc = cpu_e8m0_to_f32(blk[0]);
            const uint8_t * qs = blk + 1;
            const float * xb = xf.data() + b * 32;
            float d = 0.0f;
            if (sim_gpu_f16) {
                // Simulate GPU pk_vperm fp16 accumulation in 2 half2 lanes (low nibbles, high nibbles).
                float h0_lo = 0.0f, h0_hi = 0.0f, h1_lo = 0.0f, h1_hi = 0.0f;
                for (int j = 0; j < 16; j += 2) {
                    h0_lo = cpu_fp16_to_fp32(cpu_fp32_to_fp16(ref_e2m1(qs[j] & 0x0F) * xb[j] + h0_lo));
                    h0_hi = cpu_fp16_to_fp32(cpu_fp32_to_fp16(ref_e2m1(qs[j + 1] & 0x0F) * xb[j + 1] + h0_hi));
                    h1_lo = cpu_fp16_to_fp32(cpu_fp32_to_fp16(ref_e2m1(qs[j] >> 4) * xb[j + 16] + h1_lo));
                    h1_hi = cpu_fp16_to_fp32(cpu_fp32_to_fp16(ref_e2m1(qs[j + 1] >> 4) * xb[j + 17] + h1_hi));
                }
                const float s_lo = cpu_fp16_to_fp32(cpu_fp32_to_fp16(h0_lo + h1_lo));
                const float s_hi = cpu_fp16_to_fp32(cpu_fp32_to_fp16(h0_hi + h1_hi));
                d = s_lo + s_hi;
            } else {
                for (int j = 0; j < 16; ++j) {
                    d += ref_e2m1(qs[j] & 0x0F) * xb[j] + ref_e2m1(qs[j] >> 4) * xb[j + 16];
                }
            }
            acc += sc * d;
        }
        out[r] = acc;
    }
}

// Independent raw K-quant + q8_1 reference matching ggml-cuda vecdotq.cuh.
static float ref_q4k_block(const uint8_t * blk, const CpuBlockQ8_1 * y) {
    uint16_t dh, dmh;
    memcpy(&dh, blk, 2); memcpy(&dmh, blk + 2, 2);
    const float d = cpu_fp16_to_fp32(dh), dmin = cpu_fp16_to_fp32(dmh);
    const uint8_t * scb = blk + 4;
    const uint8_t * qs = blk + 16;
    float sum_d = 0.0f, sum_m = 0.0f;
    for (int i = 0; i < 8; ++i) {
        const int sc = i < 4 ? (scb[i] & 63) : ((scb[i + 4] & 15) | ((scb[i - 4] >> 6) << 4));
        const int mn = i < 4 ? (scb[i + 4] & 63) : ((scb[i + 4] >> 4) | ((scb[i] >> 6) << 4));
        const uint8_t * qp = qs + (i / 2) * 32;
        const int shift = (i & 1) * 4;
        int32_t dot = 0;
        for (int k = 0; k < 32; ++k) dot += (int32_t) ((qp[k] >> shift) & 0xF) * (int32_t) y[i].qs[k];
        sum_d += y[i].d * (float) (dot * sc);
        sum_m += y[i].d * (float) (y[i].sum * mn);
    }
    return d * sum_d - dmin * sum_m;
}

static float ref_q5k_block(const uint8_t * blk, const CpuBlockQ8_1 * y) {
    uint16_t dh, dmh;
    memcpy(&dh, blk, 2); memcpy(&dmh, blk + 2, 2);
    const float d = cpu_fp16_to_fp32(dh), dmin = cpu_fp16_to_fp32(dmh);
    const uint8_t * scb = blk + 4;
    const uint8_t * qh = blk + 16;
    const uint8_t * qs = blk + 48;
    float sum_d = 0.0f, sum_m = 0.0f;
    for (int i = 0; i < 8; ++i) {
        const int sc = i < 4 ? (scb[i] & 63) : ((scb[i + 4] & 15) | ((scb[i - 4] >> 6) << 4));
        const int mn = i < 4 ? (scb[i + 4] & 63) : ((scb[i + 4] >> 4) | ((scb[i] >> 6) << 4));
        const uint8_t * qp = qs + (i / 2) * 32;
        const int shift = (i & 1) * 4;
        int32_t dot = 0;
        for (int k = 0; k < 32; ++k) {
            const int q = ((qp[k] >> shift) & 0xF) | (((qh[k] >> i) & 1) << 4);
            dot += q * (int32_t) y[i].qs[k];
        }
        sum_d += y[i].d * (float) (dot * sc);
        sum_m += y[i].d * (float) (y[i].sum * mn);
    }
    return d * sum_d - dmin * sum_m;
}

static float ref_q6k_block(const uint8_t * blk, const CpuBlockQ8_1 * y) {
    const uint8_t * ql = blk, * qh = blk + 128;
    const int8_t * sc = reinterpret_cast<const int8_t *>(blk + 192);
    uint16_t dh; memcpy(&dh, blk + 208, 2);
    const float d = cpu_fp16_to_fp32(dh);
    float sumf = 0.0f;
    for (int h = 0; h < 2; ++h) {
        const uint8_t * qlh = ql + 64 * h, * qhh = qh + 32 * h;
        const int8_t * sch = sc + 8 * h;
        const CpuBlockQ8_1 * yh = y + 4 * h;
        int32_t dot_lo[4] = {}, dot_hi[4] = {};
        for (int l = 0; l < 32; ++l) {
            const int q0 = ((qlh[l] & 0xF) | (((qhh[l] >> 0) & 3) << 4)) - 32;
            const int q1 = ((qlh[l + 32] & 0xF) | (((qhh[l] >> 2) & 3) << 4)) - 32;
            const int q2 = ((qlh[l] >> 4) | (((qhh[l] >> 4) & 3) << 4)) - 32;
            const int q3 = ((qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4)) - 32;
            int32_t * dst = (l < 16) ? dot_lo : dot_hi;
            dst[0] += q0 * (int32_t) yh[0].qs[l];
            dst[1] += q1 * (int32_t) yh[1].qs[l];
            dst[2] += q2 * (int32_t) yh[2].qs[l];
            dst[3] += q3 * (int32_t) yh[3].qs[l];
        }
        for (int g = 0; g < 4; ++g) {
            sumf += yh[g].d * (float) (dot_lo[g] * (int32_t) sch[2 * g] + dot_hi[g] * (int32_t) sch[2 * g + 1]);
        }
    }
    return d * sumf;
}

static void ref_kquant_raw_mv(ggml_type t, const uint8_t * raw_mat, int K, int N, const CpuBlockQ8_1 * y, float * out) {
    const int nb = K / 256;
    const size_t bs = (t == GGML_TYPE_Q4_K) ? 144 : (t == GGML_TYPE_Q5_K) ? 176 : 210;
    const size_t rb = (size_t) nb * bs;
    for (int r = 0; r < N; ++r) {
        const uint8_t * row = raw_mat + (size_t) r * rb;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = row + (size_t) b * bs;
            if (t == GGML_TYPE_Q4_K) acc += ref_q4k_block(blk, y + b * 8);
            else if (t == GGML_TYPE_Q5_K) acc += ref_q5k_block(blk, y + b * 8);
            else acc += ref_q6k_block(blk, y + b * 8);
        }
        out[r] = acc;
    }
}

// Fill realistic random quantized blocks (finite LLM-scale weights, random quants).
static void fill_random_mxfp4(std::vector<uint8_t> & buf, int K, int N, std::mt19937 & rng) {
    const int nb = K / 32;
    buf.resize((size_t) N * (size_t) nb * 17);
    std::uniform_int_distribution<int> exp_d(118, 123);   // scales in [2^-9 .. 2^-4], typical LLM weights
    std::uniform_int_distribution<int> byte_d(0, 255);
    for (size_t b = 0; b < buf.size() / 17; ++b) {
        buf[b * 17] = (uint8_t) exp_d(rng);
        for (int j = 1; j < 17; ++j) buf[b * 17 + j] = (uint8_t) byte_d(rng);
    }
}

static void fill_random_kquant(ggml_type t, std::vector<uint8_t> & buf, int K, int N, std::mt19937 & rng) {
    const int nb = K / 256;
    const size_t bs = (t == GGML_TYPE_Q4_K) ? 144 : (t == GGML_TYPE_Q5_K) ? 176 : 210;
    buf.resize((size_t) N * (size_t) nb * bs);
    std::uniform_real_distribution<float> sc_d(0.0005f, 0.003f);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_int_distribution<int> s8_d(-16, 16);
    for (size_t b = 0; b < (size_t) N * (size_t) nb; ++b) {
        uint8_t * p = buf.data() + b * bs;
        for (size_t j = 0; j < bs; ++j) p[j] = (uint8_t) byte_d(rng);
        if (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K) {
            const uint16_t dh = cpu_fp32_to_fp16(sc_d(rng));
            const uint16_t dmh = cpu_fp32_to_fp16(sc_d(rng) * 0.5f);
            memcpy(p, &dh, 2);
            memcpy(p + 2, &dmh, 2);
        } else {
            for (int j = 0; j < 16; ++j) p[192 + j] = (uint8_t) (int8_t) s8_d(rng);
            const uint16_t dh = cpu_fp32_to_fp16(sc_d(rng));
            memcpy(p + 208, &dh, 2);
        }
    }
}

static float max_rel_err(const std::vector<float> & a, const std::vector<float> & b, float * max_abs_out = nullptr) {
    double ss = 0.0;
    for (float v : b) ss += (double) v * (double) v;
    const float rms = std::max(1e-4f, (float) std::sqrt(ss / std::max<size_t>(1, b.size())));
    float ma = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) ma = std::max(ma, std::fabs(a[i] - b[i]));
    if (max_abs_out) *max_abs_out = ma;
    return ma / rms;
}

// ============================================================================
// Test 1: New ExpCacheCfg environment switches
// ============================================================================
static void test_cfg_extensions() {
    printf("1. ExpCacheCfg async / lookahead / cpu_tier flags\n");
    auto cfg_of = [](const std::map<std::string, std::string> & env) {
        return exp_cache_cfg_from([&](const char * n) -> const char * {
            auto it = env.find(n);
            return it == env.end() ? nullptr : it->second.c_str();
        });
    };
    const ExpCacheCfg def = cfg_of({});
    check(def.async_swap && !def.lookahead && def.lookahead_slots == 4 && !def.cpu_tier,
          "defaults: async_swap=1, lookahead=0, lookahead_slots=4, cpu_tier=0");
    const ExpCacheCfg custom = cfg_of({
        {"G9_EXP_ASYNC", "0"}, {"G9_EXP_LOOKAHEAD", "1"}, {"G9_EXP_LOOKAHEAD_SLOTS", "12"}, {"G9_CPU_TIER", "1"}
    });
    check(!custom.async_swap && custom.lookahead && custom.lookahead_slots == 12 && custom.cpu_tier,
          "overrides read cleanly");
    const ExpCacheCfg clamped = cfg_of({{"G9_EXP_LOOKAHEAD_SLOTS", "999"}});
    check(clamped.lookahead_slots == 32, "G9_EXP_LOOKAHEAD_SLOTS clamped to 32");
    const ExpCacheCfg off = cfg_of({{"G9_EXP_CACHE", "off"}, {"G9_EXP_LOOKAHEAD", "1"}});
    check(!off.enabled() && !off.lookahead, "G9_EXP_CACHE=off clears lookahead");
}

// ============================================================================
// Test 2: CpuExpTier MXFP4 (MX4) accuracy, parity, union, mailbox & GB/s
// ============================================================================
static void test_cpu_mxfp4() {
    printf("2. CpuExpTier MXFP4 (MX4 layout, SIMD=%s)\n", cpu_tier_simd_active() ? "AVX2+FMA" : "portable");
    std::mt19937 rng(42);
    const int K_in = 768, N_ff = 512, K_out = 768;
    const int n_exp = 6;
    const float clamp_c = 16.0f;

    std::vector<std::vector<uint8_t>> raw_up((size_t) n_exp), raw_dn((size_t) n_exp);
    std::vector<std::vector<uint8_t>> mx4_up((size_t) n_exp), mx4_dn((size_t) n_exp);
    for (int e = 0; e < n_exp; ++e) {
        fill_random_mxfp4(raw_up[(size_t) e], K_in, N_ff, rng);
        fill_random_mxfp4(raw_dn[(size_t) e], N_ff, K_out, rng);
        mx4_up[(size_t) e].resize(cpu_mx4_mat_bytes(K_in, N_ff));
        mx4_dn[(size_t) e].resize(cpu_mx4_mat_bytes(N_ff, K_out));
        cpu_repack_mxfp4_slice(raw_up[(size_t) e].data(), K_in, 0, 0, K_in, N_ff, mx4_up[(size_t) e].data());
        cpu_repack_mxfp4_slice(raw_dn[(size_t) e].data(), N_ff, 0, 0, N_ff, K_out, mx4_dn[(size_t) e].data());
    }

    std::uniform_real_distribution<float> xdist(-0.35f, 0.35f);
    std::vector<float> x8((size_t) 8 * K_in);
    for (float & v : x8) v = xdist(rng);

    // 2a. Direct expert FFN numerical parity vs fp32 reference & GPU fp16 pk_vperm simulation.
    std::vector<float> out_simd(K_out, 0.0f), out_port(K_out, 0.0f), out_ref_f32(K_out, 0.0f), out_ref_gpu(K_out, 0.0f);
    const float w1 = 0.37f;
    cpu_eval_mxfp4_expert(mx4_up[0].data(), mx4_dn[0].data(), K_in, N_ff, K_out, clamp_c,
                          x8.data(), &w1, 1, out_simd.data(), K_out, false, false);
    cpu_eval_mxfp4_expert(mx4_up[0].data(), mx4_dn[0].data(), K_in, N_ff, K_out, clamp_c,
                          x8.data(), &w1, 1, out_port.data(), K_out, false, true);
    {
        std::vector<float> h(N_ff), p(K_out);
        ref_mxfp4_raw_mv(raw_up[0].data(), K_in, N_ff, x8.data(), h.data(), false);
        for (float & v : h) v = cpu_clamp_relu_sqr(v, clamp_c);
        ref_mxfp4_raw_mv(raw_dn[0].data(), N_ff, K_out, h.data(), p.data(), false);
        for (int i = 0; i < K_out; ++i) out_ref_f32[(size_t) i] = w1 * p[(size_t) i];
    }
    {
        std::vector<float> h(N_ff), p(K_out);
        ref_mxfp4_raw_mv(raw_up[0].data(), K_in, N_ff, x8.data(), h.data(), true);
        for (float & v : h) v = cpu_clamp_relu_sqr(v, clamp_c);
        ref_mxfp4_raw_mv(raw_dn[0].data(), N_ff, K_out, h.data(), p.data(), true);
        for (int i = 0; i < K_out; ++i) out_ref_gpu[(size_t) i] = w1 * p[(size_t) i];
    }
    float ma_f32 = 0.0f, ma_sp = 0.0f, ma_gpu = 0.0f;
    const float mr_f32 = max_rel_err(out_simd, out_ref_f32, &ma_f32);
    const float mr_sp  = max_rel_err(out_simd, out_port, &ma_sp);
    const float mr_gpu = max_rel_err(out_simd, out_ref_gpu, &ma_gpu);
    check(mr_f32 < 1e-5f, "MXFP4 vs exact fp32 reference: max_rel=" + std::to_string(mr_f32) + ", max_abs=" + std::to_string(ma_f32));
    check(mr_sp < 1e-5f,  "MXFP4 SIMD vs portable fallback: max_rel=" + std::to_string(mr_sp));
    check(mr_gpu < 5e-3f, "MXFP4 vs GPU fp16 pk_vperm sim: max_rel=" + std::to_string(mr_gpu) + ", max_abs=" + std::to_string(ma_gpu));

    // 2b. CpuExpTier mailbox async dispatch, zero-sync all-hit fast path, and 8-col verify window union.
    CpuExpTier tier;
    CpuExpTier::Config cfg;
    cfg.max_cols = 8; cfg.max_k_in = K_in; cfg.max_k_out = K_out; cfg.max_top_k = 4;
    tier.init(cfg);
    CpuExpLayerView lv;
    lv.kind = CpuExpKind::MXFP4_RELU2;
    lv.layer_idx = 3; lv.n_experts = n_exp; lv.k_in = K_in; lv.n_ff = N_ff; lv.k_out = K_out; lv.clamp_c = clamp_c;
    lv.weight_ptr = [&](int e, int m) -> const uint8_t * {
        return m == 0 ? mx4_up[(size_t) e].data() : mx4_dn[(size_t) e].data();
    };
    tier.register_layer(lv);

    // Zero-sync all-hit fast path (all ids = -1): req_seq must NOT advance!
    std::vector<int> all_hit(8 * 4, -1);
    std::vector<float> dummy_w(8 * 4, 0.25f);
    const uint64_t seq_hit = tier.submit_async(3, 8, 4, x8.data(), all_hit.data(), dummy_w.data());
    check(seq_hit == 0 && tier.mailbox().req_seq.load() == 0 && tier.stats().all_hit_skipped == 1,
          "all-hit layer: zero-sync fast path (req_seq=0, worker untouched)");

    // 8-col verify window with heavy overlap: 24 missed slots across only 4 unique experts -> 20 slots saved by union!
    std::vector<int> ids8 = {
        0, -1, 2, -1,   // col 0
        0,  1, 2, -1,   // col 1
        1,  2, 3, -1,   // col 2
        0,  3, -1, 2,   // col 3
        0,  1, 2,  3,   // col 4
        1, -1, 3, -1,   // col 5
        0,  2, -1, 3,   // col 6
        0,  1, -1, 2    // col 7
    };
    std::vector<float> wts8(32);
    for (int i = 0; i < 32; ++i) wts8[(size_t) i] = 0.1f + 0.03f * (float) (i % 7);

    std::vector<float> out_union((size_t) 8 * K_out, 0.0f);
    const bool ran = tier.run_sync(3, 8, 4, x8.data(), ids8.data(), wts8.data(), out_union.data());
    const CpuExpTierStats st = tier.stats();

    // Compare 8-col union output against independent per-column 1-col evaluation.
    std::vector<float> out_indep((size_t) 8 * K_out, 0.0f);
    for (int c = 0; c < 8; ++c) {
        for (int k = 0; k < 4; ++k) {
            const int e = ids8[(size_t) (c * 4 + k)];
            if (e < 0) continue;
            const float w = wts8[(size_t) (c * 4 + k)];
            cpu_eval_mxfp4_expert(mx4_up[(size_t) e].data(), mx4_dn[(size_t) e].data(), K_in, N_ff, K_out, clamp_c,
                                  x8.data() + (size_t) c * K_in, &w, 1,
                                  out_indep.data() + (size_t) c * K_out, K_out);
        }
    }
    const float mr_union = max_rel_err(out_union, out_indep);
    check(ran && mr_union < 1e-5f, "MXFP4 8-col union matches 1-col independent sum (max_rel=" + std::to_string(mr_union) + ")");
    check(st.unique_experts_eval == 4 && st.slots_saved_by_union == st.total_missed_slots - 4 && st.slots_saved_by_union >= 18,
          "8-col union deduplicated " + std::to_string(st.total_missed_slots) + " misses into " +
          std::to_string(st.unique_experts_eval) + " unique RAM reads (" + std::to_string(st.slots_saved_by_union) + " saved)");

    // 2c. Microbenchmark: realistic NemoChonk shard size (K=768, N_ff=2048 -> ~1.7 MiB/expert).
    const int bk_in = 768, bn_ff = 2048, bk_out = 768;
    std::vector<uint8_t> br_u, br_d, bm_u(cpu_mx4_mat_bytes(bk_in, bn_ff)), bm_d(cpu_mx4_mat_bytes(bn_ff, bk_out));
    fill_random_mxfp4(br_u, bk_in, bn_ff, rng);
    fill_random_mxfp4(br_d, bn_ff, bk_out, rng);
    cpu_repack_mxfp4_slice(br_u.data(), bk_in, 0, 0, bk_in, bn_ff, bm_u.data());
    cpu_repack_mxfp4_slice(br_d.data(), bn_ff, 0, 0, bn_ff, bk_out, bm_d.data());
    const size_t exp_b = bm_u.size() + bm_d.size();
    std::vector<float> bo((size_t) 8 * bk_out, 0.0f), bw(8, 0.25f);
    const int iters = 20;
    // Warmup
    cpu_eval_mxfp4_expert(bm_u.data(), bm_d.data(), bk_in, bn_ff, bk_out, clamp_c, x8.data(), bw.data(), 1, bo.data(), bk_out);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i)
        cpu_eval_mxfp4_expert(bm_u.data(), bm_d.data(), bk_in, bn_ff, bk_out, clamp_c, x8.data(), bw.data(), 1, bo.data(), bk_out);
    const double s1 = sec_since(t0);
    auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i)
        cpu_eval_mxfp4_expert(bm_u.data(), bm_d.data(), bk_in, bn_ff, bk_out, clamp_c, x8.data(), bw.data(), 8, bo.data(), bk_out);
    const double s8 = sec_since(t1);
    const double gbps1 = ((double) exp_b * iters) / (s1 * 1e9);
    const double gbps8_phys = ((double) exp_b * iters) / (s8 * 1e9);
    const double gbps8_eff  = ((double) exp_b * 8 * iters) / (s8 * 1e9);
    printf("  bench MXFP4 (%dx%d): 1-col %.2f GB/s (%.2f ms/exp) | 8-col union %.2f GB/s phys / %.2f GB/s eff (%.2f ms/8-col)\n",
           bk_in, bn_ff, gbps1, 1e3 * s1 / iters, gbps8_phys, gbps8_eff, 1e3 * s8 / iters);
    tier.shutdown();
}

// ============================================================================
// Test 3: CpuExpTier Q4_K / Q5_K / Q6_K (v4 layout) accuracy, union & GB/s
// ============================================================================
static void test_cpu_kquant_one(ggml_type t, const char * name) {
    std::mt19937 rng(100 + (unsigned) t);
    const int K_in = 512, N_ff = 512, K_out = 512;
    const int n_exp = 4;
    const V4Layout Lg = v4_layout(t, K_in, N_ff, 1);
    const V4Layout Lu = v4_layout(t, K_in, N_ff, 1);
    const V4Layout Ld = v4_layout(t, N_ff, K_out, 1);

    std::vector<std::vector<uint8_t>> raw_g((size_t) n_exp), raw_u((size_t) n_exp), raw_d((size_t) n_exp);
    std::vector<std::vector<uint8_t>> v4_g((size_t) n_exp), v4_u((size_t) n_exp), v4_d((size_t) n_exp);
    for (int e = 0; e < n_exp; ++e) {
        fill_random_kquant(t, raw_g[(size_t) e], K_in, N_ff, rng);
        fill_random_kquant(t, raw_u[(size_t) e], K_in, N_ff, rng);
        fill_random_kquant(t, raw_d[(size_t) e], N_ff, K_out, rng);
        v4_g[(size_t) e].resize(Lg.bytes); v4_pack(Lg, raw_g[(size_t) e].data(), v4_g[(size_t) e].data());
        v4_u[(size_t) e].resize(Lu.bytes); v4_pack(Lu, raw_u[(size_t) e].data(), v4_u[(size_t) e].data());
        v4_d[(size_t) e].resize(Ld.bytes); v4_pack(Ld, raw_d[(size_t) e].data(), v4_d[(size_t) e].data());
    }

    std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
    std::vector<float> x8((size_t) 8 * K_in);
    for (float & v : x8) v = xdist(rng);

    const int y_stride = K_in / 32;
    std::vector<CpuBlockQ8_1> y8((size_t) 8 * y_stride);
    for (int c = 0; c < 8; ++c) cpu_quantize_q8_1(x8.data() + (size_t) c * K_in, y8.data() + (size_t) c * y_stride, K_in);

    // 3a. Exact q8_1 parity vs independent vecdotq reference + SIMD vs portable parity.
    std::vector<float> out_simd(K_out, 0.0f), out_port(K_out, 0.0f), out_ref(K_out, 0.0f);
    const float w1 = 0.61f;
    cpu_eval_kquant_expert(Lg, v4_g[0].data(), Lu, v4_u[0].data(), Ld, v4_d[0].data(),
                           y8.data(), y_stride, &w1, 1, out_simd.data(), K_out, false);
    cpu_eval_kquant_expert(Lg, v4_g[0].data(), Lu, v4_u[0].data(), Ld, v4_d[0].data(),
                           y8.data(), y_stride, &w1, 1, out_port.data(), K_out, true);
    {
        std::vector<float> g(N_ff), u(N_ff), h(N_ff), p(K_out);
        ref_kquant_raw_mv(t, raw_g[0].data(), K_in, N_ff, y8.data(), g.data());
        ref_kquant_raw_mv(t, raw_u[0].data(), K_in, N_ff, y8.data(), u.data());
        for (int i = 0; i < N_ff; ++i) h[(size_t) i] = (g[(size_t) i] / (1.0f + std::exp(-g[(size_t) i]))) * u[(size_t) i];
        std::vector<CpuBlockQ8_1> yh((size_t) (N_ff / 32));
        cpu_quantize_q8_1(h.data(), yh.data(), N_ff);
        ref_kquant_raw_mv(t, raw_d[0].data(), N_ff, K_out, yh.data(), p.data());
        for (int i = 0; i < K_out; ++i) out_ref[(size_t) i] = w1 * p[(size_t) i];
    }
    float ma_ref = 0.0f, ma_sp = 0.0f;
    const float mr_ref = max_rel_err(out_simd, out_ref, &ma_ref);
    const float mr_sp  = max_rel_err(out_simd, out_port, &ma_sp);
    check(mr_ref < 1e-5f, std::string(name) + " v4 vs GPU q8_1 reference: max_rel=" + std::to_string(mr_ref) + ", max_abs=" + std::to_string(ma_ref));
    check(mr_sp < 1e-6f,  std::string(name) + " SIMD vs portable fallback: max_rel=" + std::to_string(mr_sp));

    // 3b. CpuExpTier 8-col union parity via mailbox worker pool.
    CpuExpTier tier;
    CpuExpTier::Config cfg;
    cfg.max_cols = 8; cfg.max_k_in = K_in; cfg.max_k_out = K_out; cfg.max_top_k = 3;
    tier.init(cfg);
    CpuExpLayerView lv;
    lv.kind = CpuExpKind::KQUANT_SILU;
    lv.layer_idx = 0; lv.n_experts = n_exp; lv.k_in = K_in; lv.n_ff = N_ff; lv.k_out = K_out;
    lv.L_gate = Lg; lv.L_up = Lu; lv.L_down = Ld;
    lv.weight_ptr = [&](int e, int m) -> const uint8_t * {
        return m == 0 ? v4_g[(size_t) e].data() : m == 1 ? v4_u[(size_t) e].data() : v4_d[(size_t) e].data();
    };
    tier.register_layer(lv);

    std::vector<int> ids8 = {
        0, 1, -1,  0, 2, -1,  1, 2, 3,  0, -1, 3,
        0, 1, 2,   1, -1, 2,  0, 3, -1, 2, 3, 0
    };
    std::vector<float> wts8(24);
    for (int i = 0; i < 24; ++i) wts8[(size_t) i] = 0.2f + 0.05f * (float) (i % 5);
    std::vector<float> out_u((size_t) 8 * K_out, 0.0f), out_ind((size_t) 8 * K_out, 0.0f);
    tier.run_sync(0, 8, 3, x8.data(), ids8.data(), wts8.data(), out_u.data());
    for (int c = 0; c < 8; ++c) {
        for (int k = 0; k < 3; ++k) {
            const int e = ids8[(size_t) (c * 3 + k)];
            if (e < 0) continue;
            const float w = wts8[(size_t) (c * 3 + k)];
            cpu_eval_kquant_expert(Lg, v4_g[(size_t) e].data(), Lu, v4_u[(size_t) e].data(), Ld, v4_d[(size_t) e].data(),
                                   y8.data() + (size_t) c * y_stride, y_stride, &w, 1,
                                   out_ind.data() + (size_t) c * K_out, K_out);
        }
    }
    const float mr_u = max_rel_err(out_u, out_ind);
    check(mr_u < 1e-5f && tier.stats().unique_experts_eval == 4,
          std::string(name) + " 8-col mailbox union matches 1-col (max_rel=" + std::to_string(mr_u) + ")");

    // 3c. Microbenchmark 1-col vs 8-col union.
    const size_t exp_b = Lg.mat_bytes + Lu.mat_bytes + Ld.mat_bytes;
    std::vector<float> bo((size_t) 8 * K_out, 0.0f), bw(8, 0.25f);
    const int iters = 30;
    cpu_eval_kquant_expert(Lg, v4_g[0].data(), Lu, v4_u[0].data(), Ld, v4_d[0].data(), y8.data(), y_stride, bw.data(), 1, bo.data(), K_out);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i)
        cpu_eval_kquant_expert(Lg, v4_g[0].data(), Lu, v4_u[0].data(), Ld, v4_d[0].data(), y8.data(), y_stride, bw.data(), 1, bo.data(), K_out);
    const double s1 = sec_since(t0);
    auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i)
        cpu_eval_kquant_expert(Lg, v4_g[0].data(), Lu, v4_u[0].data(), Ld, v4_d[0].data(), y8.data(), y_stride, bw.data(), 8, bo.data(), K_out);
    const double s8 = sec_since(t1);
    printf("  bench %-4s (%dx%d v4): 1-col %.2f GB/s | 8-col union %.2f GB/s phys / %.2f GB/s eff\n",
           name, K_in, N_ff, ((double) exp_b * iters) / (s1 * 1e9),
           ((double) exp_b * iters) / (s8 * 1e9), ((double) exp_b * 8 * iters) / (s8 * 1e9));
    tier.shutdown();
}

static void test_cpu_kquants() {
    printf("3. CpuExpTier K-quants (Q4_K / Q5_K / Q6_K v4 layout)\n");
    test_cpu_kquant_one(GGML_TYPE_Q4_K, "Q4_K");
    test_cpu_kquant_one(GGML_TYPE_Q5_K, "Q5_K");
    test_cpu_kquant_one(GGML_TYPE_Q6_K, "Q6_K");
}

// ============================================================================
// Test 4: ExpTransitionPredictor hit-rate gain on synthetic Markov traces
// ============================================================================
static void test_transition_predictor() {
    printf("4. ExpTransitionPredictor cross-layer Markov lookahead\n");
    const int n_layers = 16, n_exp = 256, n_hbm = 140, top_k = 8, prefetch_k = 4;
    ExpTransitionPredictor pred(n_layers, n_exp, 0.96f);
    check(pred.active() && pred.memory_bytes() < (1u << 20),
          "predictor initialized (0 VRAM, " + std::to_string(pred.memory_bytes() / 1024) + " KiB host RAM)");

    // Synthetic Markov routing trace: each expert e in layer l strongly correlates with 2 deterministic
    // cold successor experts in layer l+1 (regime A for first 120 tokens, regime B for next 120 tokens).
    std::mt19937 rng(777);
    auto is_cold = [&](int e) { return e >= n_hbm; };

    uint64_t total_lookups = 0, base_hits = 0, lookahead_hits = 0;
    uint64_t shift_lookups = 0, shift_base_hits = 0, shift_la_hits = 0;

    for (int tok = 0; tok < 240; ++tok) {
        const bool regime_b = tok >= 120;
        const int shift = regime_b ? 37 : 0;
        pred.reset_stream();
        std::vector<int> prev_ids(top_k), cur_ids(top_k);
        int pred_buf[prefetch_k];
        int n_pred = 0;

        for (int li = 0; li < n_layers; ++li) {
            if (li == 0) {
                // Realistic topic-clustered cold working set (32 domain cold experts) + hot experts.
                for (int k = 0; k < top_k; ++k) {
                    cur_ids[(size_t) k] = (k < 4) ? ((tok * 3 + k * 7) % n_hbm) : (n_hbm + shift + ((tok * 5 + k * 7) % 32));
                }
            } else {
                // 4 hot experts + 4 Markov-correlated cold experts determined by layer l-1's experts.
                for (int k = 0; k < 4; ++k) cur_ids[(size_t) k] = (prev_ids[(size_t) k] * 13 + li * 5) % n_hbm;
                for (int k = 0; k < 4; ++k) {
                    const int src = prev_ids[(size_t) (k + 4)];
                    // 90% deterministic Markov successor inside domain working set, 10% random noise
                    if ((rng() % 100) < 90) {
                        cur_ids[(size_t) (k + 4)] = n_hbm + shift + ((src * 7 + li * 11) % 32);
                    } else {
                        cur_ids[(size_t) (k + 4)] = n_hbm + (int) (rng() % (unsigned) (n_exp - n_hbm));
                    }
                }
            }

            // Evaluate hit rate after 20-token warmup (and also after regime shift warmup tok >= 145).
            if (li > 0 && tok >= 20 && tok < 120) {
                for (int e : cur_ids) {
                    ++total_lookups;
                    if (!is_cold(e)) {
                        ++base_hits;
                        ++lookahead_hits;
                    } else if (std::find(pred_buf, pred_buf + n_pred, e) != pred_buf + n_pred) {
                        ++lookahead_hits;
                    }
                }
            } else if (li > 0 && tok >= 150) {
                for (int e : cur_ids) {
                    ++shift_lookups;
                    if (!is_cold(e)) {
                        ++shift_base_hits;
                        ++shift_la_hits;
                    } else if (std::find(pred_buf, pred_buf + n_pred, e) != pred_buf + n_pred) {
                        ++shift_la_hits;
                    }
                }
            }

            pred.observe_layer(li, cur_ids.data(), top_k);
            n_pred = (li + 1 < n_layers) ? pred.predict(li, cur_ids.data(), top_k, pred_buf, prefetch_k, is_cold) : 0;
            prev_ids = cur_ids;
        }
    }

    const double base_pct = 100.0 * (double) base_hits / (double) total_lookups;
    const double la_pct = 100.0 * (double) lookahead_hits / (double) total_lookups;
    const double s_base = 100.0 * (double) shift_base_hits / (double) shift_lookups;
    const double s_la = 100.0 * (double) shift_la_hits / (double) shift_lookups;
    check(la_pct > base_pct + 20.0,
          "Markov regime A hit rate: " + std::to_string(base_pct) + "% -> " + std::to_string(la_pct) +
          "% (+" + std::to_string(la_pct - base_pct) + " pp)");
    check(s_la > s_base + 15.0,
          "adapted after regime shift B: " + std::to_string(s_base) + "% -> " + std::to_string(s_la) +
          "% (+" + std::to_string(s_la - s_base) + " pp)");
}

// ============================================================================
// Test 5: ExpLayerMajorPlan byte/transfer reduction & NEMO_STAGE_RESERVE
// ============================================================================
static void test_layer_major_plan() {
    printf("5. ExpLayerMajorPlan prefill staging & HBM2 budget\n");
    const int n_exp = 256, n_hbm = 140, top_k = 8, chunk = 1024, n_tokens = 8192;
    const size_t slot_bytes = 2621440;   // ~2.5 MiB/expert (NemoChonk MX4 shard)
    std::vector<uint8_t> is_cold((size_t) n_exp, 0);
    for (int e = n_hbm; e < n_exp; ++e) is_cold[(size_t) e] = 1;

    std::mt19937 rng(99);
    std::vector<int> routed((size_t) n_tokens * top_k);
    for (int t = 0; t < n_tokens; ++t) {
        for (int k = 0; k < top_k; ++k) {
            routed[(size_t) (t * top_k + k)] = (int) (rng() % (unsigned) n_exp);
        }
    }

    // 2.6 GiB free HBM2 with 2 GiB EXP_STAGE_RESERVE -> 600 MiB usable -> ~240 staging slots, double-buffered!
    const size_t hbm_free = (size_t) 2600 << 20;
    const ExpLayerMajorResult r = ExpLayerMajorPlan::plan(n_exp, is_cold.data(), slot_bytes,
                                                          hbm_free, chunk, n_tokens, top_k, routed.data());
    check(r.n_chunks == 8 && r.windows.size() == 1 && r.double_buffered && r.stage_slots > 0,
          "8-chunk prompt grouped into 1 layer-major window (stage_slots=" + std::to_string(r.stage_slots) +
          ", wave_slots=" + std::to_string(r.wave_slots) + ", double_buf=" + std::to_string(r.double_buffered) + ")");

    // Verify every single cold (token, k) item is scheduled exactly once and every wave fits HBM2 budget.
    size_t scheduled_cold = 0, expected_cold = 0;
    for (int id : routed) if (is_cold[(size_t) id]) ++expected_cold;
    bool waves_fit = true, slots_valid = true;
    std::vector<uint8_t> seen_slot((size_t) n_tokens * top_k, 0);
    for (const ExpLayerMajorWindow & w : r.windows) {
        for (const ExpStageWave & wave : w.waves) {
            waves_fit &= wave.dma_bytes <= r.usable_hbm_bytes;
            for (const ExpStageItem & item : wave.experts) {
                slots_valid &= item.stage_slot >= 0 && item.stage_slot < r.stage_slots && is_cold[(size_t) item.expert_id];
                for (int ts : item.token_slots) {
                    slots_valid &= ts >= 0 && ts < n_tokens * top_k && !seen_slot[(size_t) ts];
                    seen_slot[(size_t) ts] = 1;
                    ++scheduled_cold;
                }
            }
        }
    }
    check(scheduled_cold == expected_cold && waves_fit && slots_valid,
          "all " + std::to_string(scheduled_cold) + " cold assignments scheduled once, all waves <= usable HBM2");
    check(r.reduction_ratio() >= 7.0 && r.bytes_saved > 0,
          "8-chunk DMA transfer cut " + std::to_string(r.reduction_ratio()) + "x (" +
          std::to_string(r.chunk_major_dma_bytes >> 20) + " MiB -> " + std::to_string(r.layer_major_dma_bytes >> 20) + " MiB)");

    // Activation-bounded window splitting on a 16-chunk prompt (max 4 chunks/window -> 4 windows -> ~4x reduction).
    const ExpLayerMajorResult r_act = ExpLayerMajorPlan::plan(n_exp, is_cold.data(), slot_bytes,
                                                              (size_t) 2500 << 20, chunk, n_tokens, top_k, routed.data(),
                                                              EXP_STAGE_RESERVE, 4096, (size_t) 16 << 20);
    check(r_act.windows.size() == 2 && r_act.reduction_ratio() >= 3.5,
          "activation-bounded windowing: 2 windows of 4 chunks (" + std::to_string(r_act.reduction_ratio()) + "x reduction)");

    // Tight HBM2 below EXP_STAGE_RESERVE: returns 0 staging slots gracefully without underflow.
    const ExpLayerMajorResult r_tight = ExpLayerMajorPlan::plan(n_exp, is_cold.data(), slot_bytes,
                                                                (size_t) 1500 << 20, chunk, n_tokens, top_k, routed.data());
    check(r_tight.stage_slots == 0 && r_tight.windows.empty(),
          "free HBM2 below 2 GiB reserve: safely reports 0 staging slots");
}

// ============================================================================
// GPU Tests (6: ExpCache Async DMA Swap Stream, 7: ExpLookahead Prefetch Queue)
// ============================================================================
#ifndef G9_EXP_OFFLOAD_CPU_ONLY

constexpr int G_NL = 3, G_NE = 96, G_K = 1024, G_N = 256;

static std::string g_tname(int il, int m) {
    return "blk." + std::to_string(il) + (m == 0 ? ".ffn_gate_exps.weight" : m == 1 ? ".ffn_up_exps.weight" : ".ffn_down_exps.weight");
}

static void write_synth_gguf(const std::string & path) {
    const size_t mat = ggml_row_size(GGML_TYPE_Q8_0, G_K) * (size_t) G_N * G_NE;
    ggml_context * c = ggml_init({(mat + 4096) * G_NL * 3 + (1u << 20), nullptr, false});
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "g9-exp-offload-test");
    std::mt19937 r(13);
    for (int il = 0; il < G_NL; ++il) {
        for (int m = 0; m < 3; ++m) {
            ggml_tensor * t = ggml_new_tensor_3d(c, GGML_TYPE_Q8_0, G_K, G_N, G_NE);
            ggml_set_name(t, g_tname(il, m).c_str());
            uint32_t * d = static_cast<uint32_t *>(t->data);
            for (size_t i = 0; i < ggml_nbytes(t) / 4; ++i) d[i] = r();
            gguf_add_tensor(g, t);
        }
    }
    if (!gguf_write_to_file(g, path.c_str(), false)) { fprintf(stderr, "cannot write %s\n", path.c_str()); exit(1); }
    gguf_free(g);
    ggml_free(c);
}

struct GpuCard {
    struct DevGuard {
        int prev = 0;
        explicit DevGuard(int d) { (void) hipGetDevice(&prev); if (prev != d) G9_CK(hipSetDevice(d)); }
        ~DevGuard() { (void) hipSetDevice(prev); }
    };
    int dev = 0;
    Weights w;
    ExpCache ec;
    hipStream_t st = nullptr;
    explicit GpuCard(int d = 0) : dev(d) { DevGuard g(dev); G9_CK(hipStreamCreate(&st)); }
    ~GpuCard() { DevGuard g(dev); (void) hipStreamDestroy(st); }

    std::vector<const uint8_t *> table(int il, int m) const {
        DevGuard g(dev);
        std::vector<const uint8_t *> t((size_t) G_NE);
        G9_CK(hipMemcpy(t.data(), (const void *) w.mat(g_tname(il, m)).exps, t.size() * sizeof(t[0]), hipMemcpyDeviceToHost));
        return t;
    }

    bool ptr_in_hbm(int il, int e) const {
        DevGuard g(dev);
        hipMemoryType mt{};
        G9_CK(hipPointerGetAttribute(&mt, HIP_POINTER_ATTRIBUTE_MEMORY_TYPE, (hipDeviceptr_t) table(il, 0)[(size_t) e]));
        return mt == hipMemoryTypeDevice;
    }

    bool intact(const GGUFFile & f) const {
        DevGuard g(dev);
        std::vector<uint8_t> want, got;
        for (int il = 0; il < G_NL; ++il) {
            for (int m = 0; m < 3; ++m) {
                const TensorInfo & t = f.at(g_tname(il, m));
                const V4Layout & L = w.mat(t.name).L;
                want.resize(L.bytes);
                got.resize(L.mat_bytes);
                v4_pack(L, f.data(t), want.data());
                const std::vector<const uint8_t *> p = table(il, m);
                for (int e = 0; e < G_NE; ++e) {
                    G9_CK(hipMemcpy(got.data(), p[(size_t) e], L.mat_bytes, hipMemcpyDeviceToHost));
                    if (memcmp(got.data(), want.data() + (size_t) e * L.mat_bytes, L.mat_bytes) != 0) return false;
                }
            }
        }
        return true;
    }

    void hit(int il, const std::vector<uint32_t> & h) {
        DevGuard g(dev);
        G9_CK(hipMemcpy(ec.hits_ptr(il), h.data(), h.size() * sizeof(h[0]), hipMemcpyHostToDevice));
    }
};

static void test_gpu_async_and_lookahead() {
    printf("6. ExpCache async DMA swap stream & 7. ExpLookahead (GPU)\n");
    int nd = 0;
    if (hipGetDeviceCount(&nd) != hipSuccess || nd < 1) {
        printf("  SKIP no GPU device available\n");
        return;
    }
    G9_CK(hipSetDevice(0));
    const std::string path = "/tmp/g9-exp-offload-test.gguf";
    write_synth_gguf(path);
    GGUFFile f;
    f.open(path);
    std::vector<ExpLayerSpec> specs;
    for (int il = 0; il < G_NL; ++il) specs.push_back(ExpLayerSpec{il, {g_tname(il, 0), g_tname(il, 1), g_tname(il, 2)}});

    for (const char * v : {"G9_EXP_CACHE", "G9_EXP_CACHE_GB", "G9_EXP_ELASTIC", "G9_EXP_PROFILE", "G9_EXP_STATS"}) unsetenv(v);
    setenv("G9_EXP_CACHE_PCT", "50", 1);
    setenv("G9_EXP_ASYNC", "1", 1);
    setenv("G9_EXP_LOOKAHEAD", "1", 1);
    setenv("G9_EXP_LOOKAHEAD_SLOTS", "4", 1);

    // 6a. Multi-card lockstep (2 ranks across available devices) with explicit non-blocking async swap overlap.
    {
        const int dev1 = nd > 1 ? 1 : 0;
        GpuCard a(0), b(dev1);
        G9_CK(hipSetDevice(0));
        a.ec.load_n(f, a.w, specs, nullptr, 0, 0, false, nullptr, {dev1}, 2);
        const std::vector<int> counts = a.ec.hbm_counts();
        G9_CK(hipSetDevice(dev1));
        b.ec.load_n(f, b.w, specs, nullptr, 1, 0, false, &counts, {}, 2);
        G9_CK(hipSetDevice(0));

        const uint8_t * const * tab_a0 = a.w.mat(g_tname(0, 0)).exps;
        const uint8_t * const * tab_b0 = b.w.mat(g_tname(0, 0)).exps;
        check(a.ec.async_enabled() && b.ec.async_enabled() && a.ec.lookahead_enabled() && b.ec.lookahead_enabled(),
              "2-rank ExpCache loaded with async copy stream + lookahead ring");

        // Trigger hits on cold experts in all 3 layers, launch non-blocking async swaps via step_async_n.
        std::vector<uint32_t> h((size_t) G_NE, 0);
        for (int e = 60; e < 64; ++e) h[(size_t) e] = 200 + (uint32_t) e;
        for (int il = 0; il < G_NL; ++il) { a.hit(il, h); b.hit(il, h); }

        a.ec.step_async_n(16, a.st, {&b.ec}, {b.st});
        const bool pending_started = a.ec.has_pending_swaps() && b.ec.has_pending_swaps();
        // Verify ALL experts remain 100% intact WHILE async DMA is in flight (zero data races!).
        const bool intact_during = a.intact(f) && b.intact(f);
        // Commit once DMA finishes (stream-ordered via hipStreamWaitEvent + D2D + k_exp_patch).
        a.ec.flush_async_swaps_n(a.st, {&b.ec}, {b.st});
        G9_CK(hipStreamSynchronize(a.st));
        G9_CK(hipSetDevice(dev1));
        G9_CK(hipStreamSynchronize(b.st));
        G9_CK(hipSetDevice(0));

        const bool same_exps_ptr = (a.w.mat(g_tname(0, 0)).exps == tab_a0) && (b.w.mat(g_tname(0, 0)).exps == tab_b0);
        bool both_promoted = true;
        for (int il = 0; il < G_NL; ++il) both_promoted &= a.ptr_in_hbm(il, 63) && b.ptr_in_hbm(il, 63);
        check(pending_started && !a.ec.has_pending_swaps() && a.ec.async_swap_count() >= 3,
              "async swap stream: in-flight overlap started & committed (" + std::to_string(a.ec.async_swap_count()) + " async swaps)");
        check(intact_during && a.intact(f) && b.intact(f) && both_promoted && same_exps_ptr,
              "async swap safety: zero byte corruption during/after DMA, fixed DevMat::exps preserved, 2 ranks in lockstep");

        // Streaming decode cadence: 16x step_n(1) triggers deferred async swap, next step_n(1) polls & commits!
        std::vector<uint32_t> h2((size_t) G_NE, 0);
        h2[75] = 500;
        a.hit(1, h2); b.hit(1, h2);
        for (int tok = 0; tok < 16; ++tok) a.ec.step_n(1, a.st, {&b.ec}, {b.st});
        const bool tok16_pending = a.ec.has_pending_swaps();
        a.ec.flush_async_swaps_n(a.st, {&b.ec}, {b.st});
        G9_CK(hipStreamSynchronize(a.st));
        G9_CK(hipSetDevice(dev1));
        G9_CK(hipStreamSynchronize(b.st));
        G9_CK(hipSetDevice(0));
        check(tok16_pending && a.ptr_in_hbm(1, 75) && b.ptr_in_hbm(1, 75) && a.intact(f) && b.intact(f),
              "streaming decode step_n(1): auto-deferred async swap & clean commit");

        // 7. ExpLookahead prefetch queue end-to-end GPU test (observe -> prefetch -> bind -> verify HBM2 -> release -> verify GTT).
        ExpLookahead la;
        la.attach(&a.ec, {&b.ec});
        const int l0_ids[2] = {0, 1};
        const int l1_cold[2] = {80, 81};   // guaranteed cold in GTT
        const int l2_cold[2] = {82, 83};
        // Train Markov transition 0,1 -> 80,81 -> 82,83 over 3 tokens.
        for (int tok = 0; tok < 3; ++tok) {
            la.reset_token();
            la.observe_and_prefetch(0, l0_ids, 2, 2);
            la.bind(1, a.st, {b.st}, true);
            la.release(1, a.st, {b.st});
            la.observe_and_prefetch(1, l1_cold, 2, 2);
            la.bind(2, a.st, {b.st}, true);
            la.release(2, a.st, {b.st});
            la.observe_and_prefetch(2, l2_cold, 2, 2);
        }
        // Now verify live bind patches cold expert 80 into HBM2 with bit-exact bytes, and release restores GTT!
        la.reset_token();
        const int enq = la.observe_and_prefetch(0, l0_ids, 2, 2);
        const int bnd = la.bind(1, a.st, {b.st}, true);
        G9_CK(hipStreamSynchronize(a.st));
        G9_CK(hipSetDevice(dev1));
        G9_CK(hipStreamSynchronize(b.st));
        G9_CK(hipSetDevice(0));
        const bool bound_hbm = a.ptr_in_hbm(1, 80) && b.ptr_in_hbm(1, 80) && a.intact(f) && b.intact(f);
        la.release(1, a.st, {b.st});
        G9_CK(hipStreamSynchronize(a.st));
        G9_CK(hipSetDevice(dev1));
        G9_CK(hipStreamSynchronize(b.st));
        G9_CK(hipSetDevice(0));
        const bool restored_gtt = !a.ptr_in_hbm(1, 80) && !b.ptr_in_hbm(1, 80) && a.intact(f) && b.intact(f);
        check(enq >= 1 && bnd >= 1 && bound_hbm && restored_gtt && la.total_predicted_hits() > 0,
              "ExpLookahead GPU: prefetched cold experts into HBM2, intact bytes, cleanly restored to GTT");
    }

    // 6b. G9_EXP_ASYNC=0 synchronous fallback check.
    setenv("G9_EXP_ASYNC", "0", 1);
    setenv("G9_EXP_LOOKAHEAD", "0", 1);
    {
        GpuCard c;
        c.ec.load(f, c.w, specs, nullptr, 0, 0, false);
        std::vector<uint32_t> h((size_t) G_NE, 0);
        h[70] = 300;
        c.hit(0, h);
        c.ec.step(16, c.st);
        G9_CK(hipStreamSynchronize(c.st));
        check(!c.ec.async_enabled() && c.ptr_in_hbm(0, 70) && c.intact(f),
              "G9_EXP_ASYNC=0 synchronous fallback intact");
    }

    remove(path.c_str());
}
#endif

int main() {
    test_cfg_extensions();
    test_cpu_mxfp4();
    test_cpu_kquants();
    test_transition_predictor();
    test_layer_major_plan();
#ifndef G9_EXP_OFFLOAD_CPU_ONLY
    test_gpu_async_and_lookahead();
#endif
    printf(g_fail ? "\n%d FAILED\n" : "\nall ok\n", g_fail);
    return g_fail != 0;
}
