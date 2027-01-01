// g9-gemma4-test MODEL.gguf [TEXT N] | --synthetic [OUT.gguf]
//
// Modes:
//   g9-gemma4-test --synthetic [PATH]
//     Generates a small, valid synthetic Gemma 4 MoE GGUF (n_layer=2: 1 sliding + 1 global, E=256, n_ff=320 uneven split,
//     128 experts x 192 with Q4_K gate/up + Q5_1 down, vocab=512 sharded LM-head) and runs the full GPU verification suite:
//       1. G9_G4_SCRATCH_ALIAS=0 vs 1 bit-for-bit parity
//       2. k_g4_q51_items_pk16 (G9_G4_Q51_PK16=1) vs g9_sdot4 (G9_G4_Q51_PK16=0) accuracy & speed
//       3. G9_KV=f16 vs q8_0 vs rotor4 parity (prefill + decode + checkpoint save/restore)
//       4. Single-card vs 2-card G9_RSPLIT=0,1 parity (sharded LM-head, unsharded LM-head, decode graphs, check/keep,
//          prefill, checkpoint across both cards, fit_cards(), and G9_RSPLIT + G9_KV=rotor4 combined).
//
//   g9-gemma4-test MODEL.gguf
//     Original engine-vs-itself suite (prefill vs decode, ring wrap, checkpoint, check/keep, topk) + Wave 26 parity checks.
//
//   g9-gemma4-test MODEL.gguf TEXT N
//     Batched prompt passes (fp16 attention) vs decode kernels over N tokens of TEXT, measuring KLD over next 64 tokens.
#include "gemma4.h"
#include "config.h"
#include "gguf.h"
#include "text.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace g9;

namespace g9 {
struct Gemma4Fixture {
    // the live rows: every global row below n_past, the window of the sliding layers, by position (single-card f16)
    static std::vector<char> rows(const Gemma4 & m) {
        std::vector<char> all(m.rings.n), out;
        G9_CK(hipDeviceSynchronize());
        G9_CK(hipMemcpy(all.data(), m.rings.p, all.size(), hipMemcpyDeviceToHost));
        const int R = Gemma4::ring_rows(m.c), first = std::max(0, m.past - m.c.n_swa + 1);
        size_t at = 0;
        for (int i = 0; i < m.c.n_layer; ++i) {
            if (!m.c.is_swa[i]) continue;
            const size_t w = (size_t) m.sh.kv_store_width(m.c, i) * 2;
            for (int kv = 0; kv < 2; ++kv, at += R * w)
                for (int p = first; p < m.past; ++p) out.insert(out.end(), &all[at + (p % R) * w], &all[at + (p % R) * w] + w);
        }
        if (m.kvm != Gemma4KvMode::F16) return out;
        at = 0;
        for (int i = 0; i < m.c.n_layer; ++i) {
            if (m.c.is_swa[i]) continue;
            const size_t w = (size_t) m.sh.kv_store_width(m.c, i) * 2, wide = (size_t) m.sh.cache_width(m.c, i) * 2;
            std::vector<char> buf(wide * m.past);
            for (int kv = 0; kv < 2; ++kv, at += wide * m.capacity) {
                G9_CK(hipMemcpy(buf.data(), m.kv.as<char>() + at, buf.size(), hipMemcpyDeviceToHost));
                for (int p = 0; p < m.past; ++p) out.insert(out.end(), &buf[p * wide], &buf[p * wide] + w);
            }
        }
        return out;
    }
};
} // namespace g9

namespace {

struct EnvGuard {
    std::string k, prev;
    bool had = false;
    EnvGuard(const char * key, const char * val) : k(key) {
        if (const char * old = getenv(key)) { had = true; prev = old; }
        if (val) setenv(key, val, 1);
        else unsetenv(key);
    }
    ~EnvGuard() {
        if (had) setenv(k.c_str(), prev.c_str(), 1);
        else unsetenv(k.c_str());
    }
};

struct Metric {
    float max_abs = 0.0f;
    double cosine = 1.0;
    double kld = 0.0;
    int top1_a = 0, top1_b = 0;
    bool top1_match = false;
};

Metric compare_logits(const std::vector<float> & a, const std::vector<float> & b) {
    Metric m;
    const size_t n = a.size();
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < n; ++i) {
        const float d = fabsf(a[i] - b[i]);
        if (d > m.max_abs) m.max_abs = d;
        dot += (double) a[i] * (double) b[i];
        na += (double) a[i] * (double) a[i];
        nb += (double) b[i] * (double) b[i];
    }
    m.cosine = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 1.0;
    m.top1_a = (int) (std::max_element(a.begin(), a.end()) - a.begin());
    m.top1_b = (int) (std::max_element(b.begin(), b.end()) - b.begin());
    m.top1_match = (m.top1_a == m.top1_b);
    double sa = 0, sb = 0, kl = 0;
    for (size_t i = 0; i < n; ++i) {
        sa += std::exp((double) (a[i] - a[m.top1_a]));
        sb += std::exp((double) (b[i] - b[m.top1_b]));
    }
    for (size_t i = 0; i < n; ++i) {
        const double u = (double) (a[i] - a[m.top1_a]);
        const double v = (double) (b[i] - b[m.top1_b]);
        kl += (std::exp(u) / sa) * (u - v - std::log(sa) + std::log(sb));
    }
    m.kld = kl;
    return m;
}

// Build a compact, realistic Gemma 4 MoE GGUF fixture exercising every code path:
//   - n_layer = 2: layer 0 sliding (n_head_kv=4, hd=256, has attn_v), layer 1 global (n_head_kv=1, hd=512, no attn_v -> v=k)
//   - n_embd = 256, n_head = 8, n_swa = 128, n_ctx_train = 1024, n_vocab = 512 (64*2 aligned -> sharded LM-head)
//   - n_ff = 320 (5 * 64 -> uneven 128 + 192 split matching real 26B-A4B's 2112 = 1024 + 1088!)
//   - n_expert = 128, n_expert_used = 8, expert_ff = 192 (3 * 64 -> expert-ID sharding 0..63 vs 64..127!)
//   - ffn_gate_exps / ffn_up_exps: Q4_K (K=256), ffn_down_exps: Q5_1 (K=192 -> exercises k_g4_q51_items_pk16!)
void write_synthetic_gemma4_gguf(const std::string & path) {
    constexpr int n_layer = 2, E = 256, V = 512, ctx = 1024;
    constexpr int H = 8, hd_full = 512, hd_swa = 256, n_swa = 128;
    constexpr int F = 320, EXP = 128, TOP = 8, X = 192;

    ggml_init_params ip = {(size_t) 64 << 20, nullptr, false};
    ggml_context * ctx_m = ggml_init(ip);
    if (!ctx_m) throw std::runtime_error("ggml_init failed");
    gguf_context * g = gguf_init_empty();

    gguf_set_val_str(g, "general.architecture", "gemma4");
    gguf_set_val_u32(g, "gemma4.block_count", n_layer);
    gguf_set_val_u32(g, "gemma4.embedding_length", E);
    gguf_set_val_u32(g, "gemma4.context_length", ctx);
    gguf_set_val_u32(g, "gemma4.attention.head_count", H);
    gguf_set_val_u32(g, "gemma4.attention.key_length", hd_full);
    gguf_set_val_u32(g, "gemma4.attention.key_length_swa", hd_swa);
    gguf_set_val_u32(g, "gemma4.attention.value_length", hd_full);
    gguf_set_val_u32(g, "gemma4.attention.value_length_swa", hd_swa);
    gguf_set_val_u32(g, "gemma4.attention.sliding_window", n_swa);
    gguf_set_val_f32(g, "gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(g, "gemma4.final_logit_softcapping", 30.0f);
    gguf_set_val_f32(g, "gemma4.rope.freq_base", 1000000.0f);
    gguf_set_val_f32(g, "gemma4.rope.freq_base_swa", 10000.0f);
    gguf_set_val_u32(g, "gemma4.rope.dimension_count", hd_full);
    gguf_set_val_u32(g, "gemma4.rope.dimension_count_swa", hd_swa);
    gguf_set_val_u32(g, "gemma4.expert_count", EXP);
    gguf_set_val_u32(g, "gemma4.expert_used_count", TOP);
    gguf_set_val_u32(g, "gemma4.expert_feed_forward_length", X);

    const uint32_t ff_arr[n_layer] = {F, F};
    const uint32_t kv_arr[n_layer] = {4, 1};
    const uint32_t sw_arr[n_layer] = {1, 0};
    gguf_set_arr_data(g, "gemma4.feed_forward_length", GGUF_TYPE_UINT32, ff_arr, n_layer);
    gguf_set_arr_data(g, "gemma4.attention.head_count_kv", GGUF_TYPE_UINT32, kv_arr, n_layer);
    gguf_set_arr_data(g, "gemma4.attention.sliding_window_pattern", GGUF_TYPE_UINT32, sw_arr, n_layer);

    std::mt19937 rng(2604);
    std::normal_distribution<float> dist(0.0f, 0.08f);
    std::vector<float> tmp;

    auto add_vec = [&](const std::string & name, int64_t n, float mean, float sd) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx_m, GGML_TYPE_F32, n);
        ggml_set_name(t, name.c_str());
        float * d = (float *) t->data;
        std::normal_distribution<float> nd(mean, sd);
        for (int64_t i = 0; i < n; ++i) d[i] = nd(rng);
        gguf_add_tensor(g, t);
    };
    auto add_mat = [&](const std::string & name, ggml_type ty, int64_t ne0, int64_t ne1, int64_t ne2 = 1, float sd = 0.06f) {
        ggml_tensor * t = (ne2 > 1) ? ggml_new_tensor_3d(ctx_m, ty, ne0, ne1, ne2) : ggml_new_tensor_2d(ctx_m, ty, ne0, ne1);
        ggml_set_name(t, name.c_str());
        const int64_t nrows = ne1 * ne2;
        tmp.resize((size_t) ne0);
        std::normal_distribution<float> nd(0.0f, sd);
        uint8_t * dst = (uint8_t *) t->data;
        const size_t rb = ggml_row_size(ty, ne0);
        const auto * traits = ggml_get_type_traits(ty);
        for (int64_t r = 0; r < nrows; ++r) {
            for (int64_t k = 0; k < ne0; ++k) tmp[(size_t) k] = nd(rng);
            if (ty == GGML_TYPE_F32) memcpy(dst + (size_t) r * rb, tmp.data(), rb);
            else traits->from_float_ref(tmp.data(), dst + (size_t) r * rb, ne0);
        }
        gguf_add_tensor(g, t);
    };

    add_mat("token_embd.weight", GGML_TYPE_Q8_0, E, V, 1, 0.12f);
    add_vec("output_norm.weight", E, 1.0f, 0.05f);
    {
        ggml_tensor * t = ggml_new_tensor_1d(ctx_m, GGML_TYPE_F32, hd_full / 2);
        ggml_set_name(t, "rope_freqs.weight");
        float * d = (float *) t->data;
        for (int i = 0; i < hd_full / 2; ++i) d[i] = 1.0f;
        gguf_add_tensor(g, t);
    }

    for (int il = 0; il < n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool swa = (sw_arr[il] != 0);
        const int hd = swa ? hd_swa : hd_full;
        const int kh = (int) kv_arr[il];
        const int q_dim = H * hd, kv_dim = kh * hd;
        for (const char * nm : {"attn_norm.weight", "post_attention_norm.weight", "ffn_norm.weight",
                                "post_ffw_norm.weight", "post_ffw_norm_1.weight", "post_ffw_norm_2.weight",
                                "pre_ffw_norm_2.weight", "ffn_gate_inp.scale"})
            add_vec(p + nm, E, 1.0f, 0.05f);
        add_vec(p + "attn_q_norm.weight", hd, 1.0f, 0.05f);
        add_vec(p + "attn_k_norm.weight", hd, 1.0f, 0.05f);
        add_vec(p + "layer_output_scale.weight", 1, 0.95f, 0.02f);
        add_vec(p + "ffn_down_exps.scale", EXP, 1.0f, 0.05f);
        add_mat(p + "attn_q.weight", GGML_TYPE_Q8_0, E, q_dim);
        add_mat(p + "attn_k.weight", GGML_TYPE_Q8_0, E, kv_dim);
        if (swa) add_mat(p + "attn_v.weight", GGML_TYPE_Q8_0, E, kv_dim);   // global layer omits attn_v -> exercises v=k!
        add_mat(p + "attn_output.weight", GGML_TYPE_Q8_0, q_dim, E);
        add_mat(p + "ffn_gate.weight", GGML_TYPE_Q8_0, E, F);
        add_mat(p + "ffn_up.weight", GGML_TYPE_Q8_0, E, F);
        add_mat(p + "ffn_down.weight", GGML_TYPE_Q8_0, F, E);
        add_mat(p + "ffn_gate_inp.weight", GGML_TYPE_F32, E, EXP, 1, 0.25f);
        add_mat(p + "ffn_gate_exps.weight", GGML_TYPE_Q4_K, E, X, EXP, 0.06f);
        add_mat(p + "ffn_up_exps.weight", GGML_TYPE_Q4_K, E, X, EXP, 0.06f);
        add_mat(p + "ffn_down_exps.weight", GGML_TYPE_Q5_1, X, E, EXP, 0.06f);
    }

    gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    ggml_free(ctx_m);
}

int run_wave26_suite(const GGUFFile & f, const Gemma4Config & cfg) {
    int bad = 0;
    const int V = cfg.n_vocab;
    const int ctx = std::min(512, cfg.n_ctx_train);
    std::vector<int32_t> prompt(160);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (int32_t) ((i * 37 + 13) % V);
    const int32_t dec_toks[4] = {7 % V, 29 % V, 113 % V, 211 % V};
    const int32_t chk_toks[4] = {17 % V, 43 % V, 89 % V, 157 % V};

    // ---- 1. Scratch aliasing parity (G9_G4_SCRATCH_ALIAS=0 vs 1): MUST be bit-for-bit identical ----
    {
        EnvGuard g_rs("G9_RSPLIT", "0");
        EnvGuard g_kv("G9_KV", "f16");
        EnvGuard g_pk("G9_G4_Q51_PK16", "0");
        std::vector<float> lg0(V), lg1(V), chk0(V), chk1(V);
        for (int alias = 0; alias < 2; ++alias) {
            EnvGuard g_al("G9_G4_SCRATCH_ALIAS", alias ? "1" : "0");
            Gemma4 m(f, cfg, ctx);
            m.prefill(prompt);
            for (int32_t t : dec_toks) m.decode(t);
            m.logits_to_host(alias ? lg1.data() : lg0.data());
            m.check(chk_toks, 4);
            m.keep(2);
            m.decode(chk_toks[2]);
            m.logits_to_host(alias ? chk1.data() : chk0.data());
        }
        const bool same_dec = (lg0 == lg1), same_chk = (chk0 == chk1);
        printf("[1/4] scratch_alias (0 vs 1): decode=%s, check/keep=%s\n",
               same_dec ? "BIT-EXACT" : "DIFFER", same_chk ? "BIT-EXACT" : "DIFFER");
        bad += !same_dec + !same_chk;
    }

    // ---- 2. k_g4_q51_items_pk16 (G9_G4_Q51_PK16=1) vs g9_sdot4 (0) accuracy & speed ----
    {
        EnvGuard g_rs("G9_RSPLIT", "0");
        EnvGuard g_kv("G9_KV", "f16");
        EnvGuard g_al("G9_G4_SCRATCH_ALIAS", "1");
        std::vector<int32_t> long_p(256);
        for (size_t i = 0; i < long_p.size(); ++i) long_p[i] = (int32_t) ((i * 53 + 3) % V);
        std::vector<float> lg_sdot(V), lg_pk16(V);
        double ms_sdot = 0, ms_pk16 = 0;
        for (int pk = 0; pk < 2; ++pk) {
            EnvGuard g_pk("G9_G4_Q51_PK16", pk ? "1" : "0");
            Gemma4 m(f, cfg, ctx);
            // Warmup + timed prefill (exercises k_g4_q51_items[_pk16] heavily!)
            m.prefill(long_p);
            G9_CK(hipStreamSynchronize(m.stream()));
            const auto t0 = std::chrono::steady_clock::now();
            for (int rep = 0; rep < 3; ++rep) {
                m.reset();
                m.prefill(long_p);
                G9_CK(hipStreamSynchronize(m.stream()));
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 3.0;
            m.logits_to_host(pk ? lg_pk16.data() : lg_sdot.data());
            if (pk) ms_pk16 = ms; else ms_sdot = ms;
        }
        const Metric met = compare_logits(lg_sdot, lg_pk16);
        const bool ok = met.cosine > 0.9995 && met.kld < 1e-3 && met.max_abs < 0.20f && met.top1_match;
        printf("[2/4] q51_pk16 vs g9_sdot4: max_abs=%.5f cos=%.6f kld=%.6f top1=%d/%d (%s); prefill sdot=%.2f ms pk16=%.2f ms (%.2fx)\n",
               met.max_abs, met.cosine, met.kld, met.top1_a, met.top1_b, ok ? "PASS" : "FAIL",
               ms_sdot, ms_pk16, ms_sdot / std::max(0.001, ms_pk16));
        bad += !ok;
    }

    // ---- 3. Global KV precision (f16 vs q8_0 vs rotor4) parity + checkpoint save/restore ----
    std::vector<float> ref_f16(V), ref_f16_chk(V);
    std::vector<int32_t> ref_top_ids(16);
    std::vector<float> ref_top_vals(16);
    {
        EnvGuard g_rs("G9_RSPLIT", "0");
        EnvGuard g_al("G9_G4_SCRATCH_ALIAS", "1");
        EnvGuard g_pk("G9_G4_Q51_PK16", "0");
        for (const char * kv_name : {"f16", "q8_0", "rotor4"}) {
            EnvGuard g_kv("G9_KV", kv_name);
            Gemma4 m(f, cfg, ctx);
            m.prefill(prompt);   // 160 tokens > GEMMA4_KV_SINK + GEMMA4_KV_RECENT (68) -> tests both low-bit body & FP16 window!
            for (int32_t t : dec_toks) m.decode(t);
            std::vector<float> lg(V), lg_after_ckpt(V);
            m.logits_to_host(lg.data());

            // Checkpoint save & restore test (including global kv_win when low-bit!)
            G9_CK(hipStreamSynchronize(m.stream()));
            const auto regs = m.state_regions();
            std::vector<std::vector<char>> saved(regs.size());
            for (size_t i = 0; i < regs.size(); ++i) {
                saved[i].resize(regs[i].bytes);
                G9_CK(hipMemcpy(saved[i].data(), regs[i].dev, regs[i].bytes, hipMemcpyDeviceToHost));
            }
            const int saved_past = m.n_past();
            m.decode(chk_toks[0]);
            std::vector<float> want_next(V);
            m.logits_to_host(want_next.data());
            m.prefill(std::vector<int32_t>(40, chk_toks[1]));
            G9_CK(hipStreamSynchronize(m.stream()));
            for (size_t i = 0; i < regs.size(); ++i)
                G9_CK(hipMemcpy(regs[i].dev, saved[i].data(), regs[i].bytes, hipMemcpyHostToDevice));
            m.resume(saved_past);
            m.decode(chk_toks[0]);
            m.logits_to_host(lg_after_ckpt.data());
            const bool ckpt_ok = (want_next == lg_after_ckpt);

            if (!strcmp(kv_name, "f16")) {
                ref_f16 = lg;
                m.check(chk_toks, 4);
                m.keep(2);
                m.decode(chk_toks[2]);
                m.logits_to_host(ref_f16_chk.data());
                m.topk(1, 16, ref_top_ids.data(), ref_top_vals.data());
                printf("[3/4] G9_KV=f16 baseline: global_bytes=%zu B/tok, ckpt=%s\n",
                       Gemma4::global_bytes(cfg, Gemma4KvMode::F16), ckpt_ok ? "BIT-EXACT" : "DIFFER");
                bad += !ckpt_ok;
            } else {
                const Metric met = compare_logits(ref_f16, lg);
                const double min_cos = strcmp(kv_name, "rotor4") == 0 ? 0.985 : 0.995;
                const bool ok = ckpt_ok && met.cosine > min_cos && met.kld < 0.05 && met.top1_match;
                printf("[3/4] G9_KV=%-6s vs f16: global_bytes=%zu B/tok, max_abs=%.4f cos=%.6f kld=%.6f top1=%d/%d ckpt=%s (%s)\n",
                       kv_name, Gemma4::global_bytes(cfg, gemma4_parse_kv_mode(kv_name)),
                       met.max_abs, met.cosine, met.kld, met.top1_a, met.top1_b,
                       ckpt_ok ? "BIT-EXACT" : "DIFFER", ok ? "PASS" : "FAIL");
                bad += !ok;
            }
        }
    }

    // ---- 4. Single-card vs Dual-card G9_RSPLIT=0,1 parity ----
    {
        const int ndev = device_visible_count();
        const bool dup_fallback = (ndev < 2);
        const char * rsplit_val = dup_fallback ? "0,0" : "0,1";
        EnvGuard g_dup("G9_ALLOW_DUP_DEVS", dup_fallback ? "1" : "0");
        EnvGuard g_rs("G9_RSPLIT", rsplit_val);
        EnvGuard g_al("G9_G4_SCRATCH_ALIAS", "1");
        EnvGuard g_pk("G9_G4_Q51_PK16", "0");

        // Verify fit_cards() planning report
        const FitCards fc = Gemma4::fit_cards(f, cfg, true);
        printf("[4/4] G9_RSPLIT=%s (%s, %zu card entry(ies)): ",
               rsplit_val, dup_fallback ? "single-GPU host-sync fallback" : "dual-GPU", fc.c.size());
        for (size_t i = 0; i < fc.c.size(); ++i) {
            printf("dev%d[w=%.1fMiB fix=%.1fMiB kv=%zuB/t]%s",
                   fc.c[i].dev, fc.c[i].p.weights / 1048576.0, fc.c[i].p.fixed / 1048576.0, fc.c[i].p.per_token,
                   i + 1 < fc.c.size() ? " " : "\n");
        }

        for (int lm_shard : {1, 0}) {
            EnvGuard g_lm("G9_G4_RS_LM", lm_shard ? "1" : "0");
            EnvGuard g_kv("G9_KV", "f16");
            Gemma4 m(f, cfg, ctx);
            if (m.n_ranks() != 2) { printf("FAIL: expected n_ranks()==2, got %d\n", m.n_ranks()); ++bad; continue; }
            m.prefill(prompt);
            for (int32_t t : dec_toks) m.decode(t);
            std::vector<float> lg(V), lg_chk(V);
            m.logits_to_host(lg.data());

            // Checkpoint across both cards
            const auto regs = m.state_regions();
            std::vector<std::vector<char>> saved(regs.size());
            G9_CK(hipStreamSynchronize(m.stream()));
            for (size_t i = 0; i < regs.size(); ++i) {
                if (regs[i].s) G9_CK(hipStreamSynchronize(regs[i].s));
                saved[i].resize(regs[i].bytes);
                G9_CK(hipMemcpyAsync(saved[i].data(), regs[i].dev, regs[i].bytes, hipMemcpyDeviceToHost, regs[i].s ? regs[i].s : m.stream()));
            }
            G9_CK(hipStreamSynchronize(m.stream()));
            for (size_t i = 0; i < regs.size(); ++i) if (regs[i].s) G9_CK(hipStreamSynchronize(regs[i].s));
            const int sp = m.n_past();
            m.decode(chk_toks[0]);
            std::vector<float> want_next(V), got_next(V);
            m.logits_to_host(want_next.data());
            m.prefill(std::vector<int32_t>(32, chk_toks[1]));
            for (size_t i = 0; i < regs.size(); ++i)
                G9_CK(hipMemcpyAsync(regs[i].dev, saved[i].data(), regs[i].bytes, hipMemcpyHostToDevice, regs[i].s ? regs[i].s : m.stream()));
            G9_CK(hipStreamSynchronize(m.stream()));
            for (size_t i = 0; i < regs.size(); ++i) if (regs[i].s) G9_CK(hipStreamSynchronize(regs[i].s));
            m.resume(sp);
            m.decode(chk_toks[0]);
            m.logits_to_host(got_next.data());
            const bool ckpt_ok = (want_next == got_next);

            // Check / keep + sharded two-rank top-K parity
            m.check(chk_toks, 4);
            m.keep(2);
            m.decode(chk_toks[2]);
            m.logits_to_host(lg_chk.data());
            std::vector<int32_t> top_ids(16);
            std::vector<float> top_vals(16);
            m.topk(1, 16, top_ids.data(), top_vals.data());

            // Verify topk matches sorting lg_chk exactly!
            std::vector<int32_t> expect_ids(V);
            for (int i = 0; i < V; ++i) expect_ids[i] = i;
            std::partial_sort(expect_ids.begin(), expect_ids.begin() + 16, expect_ids.end(),
                              [&](int a, int b) { return lg_chk[a] > lg_chk[b] || (lg_chk[a] == lg_chk[b] && a < b); });
            bool topk_self_ok = true;
            for (int k = 0; k < 16; ++k)
                topk_self_ok = topk_self_ok && (top_ids[k] == expect_ids[k]) && (top_vals[k] == lg_chk[expect_ids[k]]);

            const Metric m_dec = compare_logits(ref_f16, lg);
            const Metric m_chk = compare_logits(ref_f16_chk, lg_chk);
            const bool ok = ckpt_ok && topk_self_ok &&
                            m_dec.max_abs < 0.25f && m_dec.cosine > 0.9995 && m_dec.kld < 1e-3 &&
                            m_chk.max_abs < 0.25f && m_chk.cosine > 0.9995 && m_chk.kld < 1e-3 &&
                            m_dec.top1_match && m_chk.top1_match;
            printf("      lm_shard=%d: dec(max=%.2e cos=%.7f) chk(max=%.2e cos=%.7f) topk_exact=%d ckpt=%s (%s)\n",
                   lm_shard, m_dec.max_abs, m_dec.cosine, m_chk.max_abs, m_chk.cosine,
                   topk_self_ok ? 1 : 0, ckpt_ok ? "OK" : "FAIL", ok ? "PASS" : "FAIL");
            bad += !ok;
        }

        // Combined G9_RSPLIT=0,1 + G9_KV=rotor4 + G9_G4_Q51_PK16=1 + G9_G4_SCRATCH_ALIAS=1!
        {
            EnvGuard g_lm("G9_G4_RS_LM", "1");
            EnvGuard g_kv("G9_KV", "rotor4");
            EnvGuard g_pk1("G9_G4_Q51_PK16", "1");
            Gemma4 m(f, cfg, ctx);
            m.prefill(prompt);
            for (int32_t t : dec_toks) m.decode(t);
            std::vector<float> lg(V);
            m.logits_to_host(lg.data());
            const Metric met = compare_logits(ref_f16, lg);
            const bool ok = met.cosine > 0.985 && met.kld < 0.05 && met.top1_match;
            printf("      combined(rsplit+rotor4+pk16+alias): max_abs=%.4f cos=%.6f kld=%.6f top1=%d/%d (%s)\n",
                   met.max_abs, met.cosine, met.kld, met.top1_a, met.top1_b, ok ? "PASS" : "FAIL");
            bad += !ok;
        }
    }

    return bad;
}

} // namespace

int main(int argc, char ** argv) try {
    if (argc == 2 && !strcmp(argv[1], "--synthetic")) {
        char tpl[] = "/tmp/g9-gemma4-synth-XXXXXX";
        const int fd = mkstemp(tpl);
        if (fd < 0) throw std::runtime_error("mkstemp failed");
        close(fd);
        const std::string path = std::string(tpl) + ".gguf";
        unlink(tpl);
        write_synthetic_gemma4_gguf(path);
        int bad = 0;
        try {
            GGUFFile f;
            f.open(path);
            const Gemma4Config cfg = load_gemma4_config(f);
            printf("Synthetic fixture: %s\n", cfg.summary().c_str());
            bad = run_wave26_suite(f, cfg);
        } catch (...) {
            unlink(path.c_str());
            throw;
        }
        unlink(path.c_str());
        printf("%s\n", bad ? "FAIL" : "PASS");
        return bad != 0;
    }
    if (argc == 3 && !strcmp(argv[1], "--synthetic")) {
        const std::string path = argv[2];
        write_synthetic_gemma4_gguf(path);
        GGUFFile f;
        f.open(path);
        const Gemma4Config cfg = load_gemma4_config(f);
        printf("Synthetic fixture (%s): %s\n", path.c_str(), cfg.summary().c_str());
        const int bad = run_wave26_suite(f, cfg);
        printf("%s\n", bad ? "FAIL" : "PASS");
        return bad != 0;
    }
    if (argc != 2 && argc != 4) {
        fprintf(stderr, "usage: g9-gemma4-test MODEL.gguf [TEXT N] | --synthetic [OUT.gguf]\n");
        return 2;
    }
    GGUFFile f;
    f.open(argv[1]);
    const ModelConfig mc = load_config(f);
    if (mc.arch != Arch::GEMMA4) throw std::runtime_error("not a Gemma 4 file");
    printf("%s\n", mc.summary().c_str());
    Text tx(argv[1]);
    const auto seed = tx.tokenize("The harbour was quiet that morning, and nobody on the quay had seen the ferry leave.\n", false, false);
    if (argc == 4) {
        // the batched prompt passes (fp16 attention) against the decode kernels: N tokens of the text read by each, then the logits of
        // the next 64. For contexts longer than a kldbase file can hold
        std::ifstream in(argv[2]);
        std::stringstream ss;
        ss << in.rdbuf();
        const auto t = tx.tokenize(ss.str(), true, false);
        const int n = std::stoi(argv[3]), more = 64, V = mc.gemma.n_vocab;
        if ((int) t.size() < n + more) throw std::runtime_error("the text has " + std::to_string(t.size()) + " tokens");
        std::vector<float> row[2];
        for (int wide = 0; wide < 2; ++wide) {
            setenv("G9_GEMMA_GEMM", wide ? "1" : "0", 1);
            Gemma4 m(f, mc.gemma, n + 2 * more);
            row[wide].resize((size_t) more * V);
            m.prefill(std::vector<int32_t>(t.begin(), t.begin() + n));
            for (int i = 0; i < more; ++i) { m.decode(t[n + i]); m.logits_to_host(&row[wide][(size_t) i * V]); }
        }
        double sum = 0;
        int same = 0;
        for (int i = 0; i < more; ++i) {
            const float * p = &row[0][(size_t) i * V], * q = &row[1][(size_t) i * V];
            const int a = int(std::max_element(p, p + V) - p), b = int(std::max_element(q, q + V) - q);
            double sp = 0, sq = 0, k = 0;
            for (int j = 0; j < V; ++j) { sp += std::exp(double(p[j] - p[a])); sq += std::exp(double(q[j] - q[b])); }
            for (int j = 0; j < V; ++j) { const double u = p[j] - p[a], v = q[j] - q[b]; k += std::exp(u) / sp * (u - v - std::log(sp) + std::log(sq)); }
            sum += k;
            same += a == b;
        }
        printf("after %d tokens: batched passes against the decode kernels, mean KLD %.6f, same top %d of %d\n", n, sum / more, same, more);
        return 0;
    }
    setenv("G9_GEMMA_GEMM", "0", 1);
    Gemma4 m(f, mc.gemma, 4096);
    int bad = 0;
    std::vector<float> a(m.n_vocab()), b(m.n_vocab());
    // one pass, a pass and a bit, past the window, past the ring
    for (int n : {5, Gemma4::narrow, Gemma4::narrow + 9, Gemma4::ring_rows(mc.gemma) + 17}) {
        std::vector<int32_t> t;
        for (int i = 0; i < n; ++i) t.push_back(seed[i % seed.size()]);
        const auto t0 = std::chrono::steady_clock::now();
        m.reset();
        m.prefill(t);
        m.logits_to_host(a.data());
        const auto t1 = std::chrono::steady_clock::now();
        const auto ra = Gemma4Fixture::rows(m);
        const auto t2 = std::chrono::steady_clock::now();
        m.reset();
        for (int32_t x : t) m.decode(x);
        m.logits_to_host(b.data());
        const auto t3 = std::chrono::steady_clock::now();
        const auto rb = Gemma4Fixture::rows(m);
        const bool same = a == b, rows = ra == rb;
        bad += !same + !rows;
        printf("%5d tokens: logits %s, cache %s; in passes %.1f tok/s, one by one %.1f tok/s\n", n, same ? "equal" : "DIFFER", rows ? "equal" : "DIFFER",
               n / std::chrono::duration<double>(t1 - t0).count(), n / std::chrono::duration<double>(t3 - t2).count());
    }
    // a checkpoint of the ring at 1500 tokens, 300 others read over it, then back
    std::vector<int32_t> t;
    for (int i = 0; i < 1500; ++i) t.push_back(seed[i % seed.size()]);
    m.reset();
    m.prefill(t);
    G9_CK(hipStreamSynchronize(m.stream()));
    const auto regs = m.state_regions();
    std::vector<std::vector<char>> save(regs.size());
    for (size_t i = 0; i < regs.size(); ++i) {
        if (regs[i].s) G9_CK(hipStreamSynchronize(regs[i].s));
        save[i].resize(regs[i].bytes);
        G9_CK(hipMemcpyAsync(save[i].data(), regs[i].dev, regs[i].bytes, hipMemcpyDeviceToHost, regs[i].s ? regs[i].s : m.stream()));
    }
    G9_CK(hipStreamSynchronize(m.stream()));
    for (size_t i = 0; i < regs.size(); ++i) if (regs[i].s) G9_CK(hipStreamSynchronize(regs[i].s));
    m.decode(seed[0]);
    m.logits_to_host(a.data());
    m.prefill(std::vector<int32_t>(300, seed[1]));
    G9_CK(hipStreamSynchronize(m.stream()));
    for (size_t i = 0; i < regs.size(); ++i)
        G9_CK(hipMemcpyAsync(regs[i].dev, save[i].data(), regs[i].bytes, hipMemcpyHostToDevice, regs[i].s ? regs[i].s : m.stream()));
    G9_CK(hipStreamSynchronize(m.stream()));
    for (size_t i = 0; i < regs.size(); ++i) if (regs[i].s) G9_CK(hipStreamSynchronize(regs[i].s));
    m.resume(1500);
    m.decode(seed[0]);
    m.logits_to_host(b.data());
    printf("checkpoint: logits %s\n", a == b ? "equal" : "DIFFER");
    bad += a != b;
    // a check of n tokens has decode()'s logits in every column, and keeping fewer leaves decode()'s state
    const int V = m.n_vocab();
    const std::vector<int32_t> all = t;
    for (int n : {2, 5, Gemma4::few}) {
        t.assign(all.begin(), all.begin() + (n == Gemma4::few ? mc.gemma.n_swa + 60 : 100 * n));   // the last one past the window
        std::vector<std::vector<float>> want(n + 1, std::vector<float>(V));
        m.reset();
        m.prefill(t);
        for (int i = 0; i <= n; ++i) { m.decode(seed[(3 * i + 1) % seed.size()]); m.logits_to_host(want[i].data()); }
        m.reset();
        m.prefill(t);
        std::vector<int32_t> col;
        for (int i = 0; i < n; ++i) col.push_back(seed[(3 * i + 1) % seed.size()]);
        m.check(col.data(), n);
        int same = 0;
        for (int i = 0; i < n; ++i) { m.logits_to_host(b.data(), i); same += b == want[i]; }
        m.keep(n / 2);
        m.decode(col[n / 2]);
        m.logits_to_host(b.data());
        const bool back = b == want[n / 2];
        int32_t id; float v;
        m.topk(1, 1, &id, &v);
        bool top = id == int(std::max_element(b.begin(), b.end()) - b.begin());
        std::vector<int32_t> by(V), got(64);
        std::vector<float> gv(64);
        for (int i = 0; i < V; ++i) by[i] = i;
        std::partial_sort(by.begin(), by.begin() + 64, by.end(), [&](int x, int y) { return b[x] > b[y] || (b[x] == b[y] && x < y); });
        for (int K : {20, 64}) { m.topk(1, K, got.data(), gv.data()); top = top && std::equal(by.begin(), by.begin() + K, got.begin()) && gv[K - 1] == b[by[K - 1]]; }
        printf("check of %d: %d columns equal, after keep(%d) %s, top-k %s\n", n, same, n / 2, back ? "equal" : "DIFFER", top ? "right" : "WRONG");
        bad += same != n || !back || !top;
    }
    printf("%s\n", bad ? "FAIL" : "PASS");
    return bad != 0;
} catch (const std::exception & e) {
    fprintf(stderr, "g9-gemma4-test: %s\n", e.what());
    return 2;
}
