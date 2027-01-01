// Pure C++17 host-only VRAM planning, BF16 router packing, sharding rules, and phase-aliased scratch
// layout helpers for Qwen4-35B-A3B (Wave 25 Track A).
//
// Zero HIP / ROCm dependencies so host unit tests (tests/test_qwen4_vram_tight.cpp), fit.cpp (Track D),
// and the GPU runtime (qwen35.hip / qwen4_*.inc / tsplit.inc) share one exact source of truth.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace g9 {

inline constexpr size_t q4_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

// GGML type numeric IDs (matches src/core/gguf_file.h ggml_type enum without requiring GPU headers).
constexpr int Q4_GGML_F32  = 0;
constexpr int Q4_GGML_F16  = 1;
constexpr int Q4_GGML_Q8_0 = 8;
constexpr int Q4_GGML_Q4_K = 12;
constexpr int Q4_GGML_Q5_K = 13;
constexpr int Q4_GGML_Q6_K = 14;
constexpr int Q4_GGML_BF16 = 30;

// Q8_1 block size helper (32 elements -> 36 bytes = 2 B fp16 d + 2 B fp16 s + 32 B int8 qs).
inline constexpr size_t q4_q8_1_bytes(int64_t n_elem) {
    return (size_t) ((n_elem + 31) / 32) * 36u;
}

// ---------------------------------------------------------------- Env / policy configuration

enum class Q4IpHostMode : int {
    OFF  = 0,
    ON   = 1,
    AUTO = 2,
};

struct Q4VramTightCfg {
    bool vram_tight    = false;   // G9_VRAM_TIGHT=1 (global tight-VRAM profile)
    bool gemm_1slot    = false;   // G9_GEMM_1SLOT=1 (single prefill fp16 weight slot)
    bool router_bf16   = true;    // G9_Q4_ROUTER_BF16 (default 1 on Qwen4: direct BF16 load if lossless)
    bool rs_shexp      = false;   // G9_RS_SHEXP (default 1 when G9_VRAM_TIGHT=1, else 0)
    bool scratch_alias = true;    // G9_Q4_SCRATCH_ALIAS (default 1 on Qwen4: 256B-aligned phase arena)
    bool hc_compact    = false;   // G9_Q4_HC_COMPACT (opt-in 1: ROW layout for hc_*_down_inject, -40.8 MiB/card)
    bool rs_mtp        = true;    // G9_RS_MTP (default 1: shard blk.>=n_layer for Q4_K/Q5_K/Q6_K/Q8_0)
    Q4IpHostMode ip_host = Q4IpHostMode::OFF;   // G9_QSA_IP_HOST=0|1|auto (auto when G9_VRAM_TIGHT=1)

    static bool parse_bool(const char * s, bool def) {
        if (!s || !*s) return def;
        if (!std::strcmp(s, "0") || !std::strcmp(s, "false") || !std::strcmp(s, "off") || !std::strcmp(s, "no")) return false;
        if (!std::strcmp(s, "1") || !std::strcmp(s, "true")  || !std::strcmp(s, "on")  || !std::strcmp(s, "yes")) return true;
        return std::atoi(s) != 0;
    }

    static Q4IpHostMode parse_ip_host(const char * s, bool vram_tight_default) {
        if (!s || !*s) return vram_tight_default ? Q4IpHostMode::AUTO : Q4IpHostMode::OFF;
        if (!std::strcmp(s, "auto") || !std::strcmp(s, "AUTO")) return Q4IpHostMode::AUTO;
        return parse_bool(s, false) ? Q4IpHostMode::ON : Q4IpHostMode::OFF;
    }

    static Q4VramTightCfg parse(const char * e_tight,
                                const char * e_gemm1,
                                const char * e_rb16,
                                const char * e_shexp,
                                const char * e_alias,
                                const char * e_hc_compact,
                                const char * e_rs_mtp,
                                const char * e_ip_host) {
        Q4VramTightCfg c;
        c.vram_tight    = parse_bool(e_tight, false);
        c.gemm_1slot    = parse_bool(e_gemm1, false);
        c.router_bf16   = parse_bool(e_rb16, true);
        c.rs_shexp      = parse_bool(e_shexp, c.vram_tight);
        c.scratch_alias = parse_bool(e_alias, true);
        c.hc_compact    = parse_bool(e_hc_compact, false);
        c.rs_mtp        = parse_bool(e_rs_mtp, true);
        c.ip_host       = parse_ip_host(e_ip_host, c.vram_tight);
        return c;
    }

    static Q4VramTightCfg from_env() {
        return parse(std::getenv("G9_VRAM_TIGHT"),
                     std::getenv("G9_GEMM_1SLOT"),
                     std::getenv("G9_Q4_ROUTER_BF16"),
                     std::getenv("G9_RS_SHEXP"),
                     std::getenv("G9_Q4_SCRATCH_ALIAS"),
                     std::getenv("G9_Q4_HC_COMPACT"),
                     std::getenv("G9_RS_MTP"),
                     std::getenv("G9_QSA_IP_HOST"));
    }
};

// Decide whether QSA pooled indexer keys (ip_[il]) should reside in mapped pinned host RAM.
// Auto threshold: free VRAM after weights & KV < 1.0 GiB (or ip_total_bytes would leave < 512 MiB).
inline bool q4_should_use_ip_host(Q4IpHostMode mode, bool kvh_on, size_t free_vram_bytes, size_t ip_total_bytes) {
    if (!kvh_on) return false;
    if (mode == Q4IpHostMode::ON) return true;
    if (mode == Q4IpHostMode::OFF) return false;
    constexpr size_t AUTO_THRESH = size_t(1) << 30;   // 1.0 GiB
    constexpr size_t MIN_AFTER   = size_t(512) << 20; // 512 MiB
    return free_vram_bytes < AUTO_THRESH || free_vram_bytes < ip_total_bytes + MIN_AFTER;
}

// Compute total pooled indexer key bytes across n_attn attention layers for n_ctx tokens.
inline size_t q4_ip_total_bytes(int n_attn, int n_ctx, int idx_pool, int idx_dim, bool ip_q8) {
    if (n_attn <= 0 || n_ctx <= 0 || idx_pool <= 0) return 0;
    const size_t nblk = (size_t) n_ctx / (size_t) idx_pool + 1u;
    const size_t rows = (nblk + 63u) / 64u * 64u;   // matches q4_ip_rows()
    const size_t rb   = ip_q8 ? 136u : (size_t) idx_dim * 2u;
    return (size_t) n_attn * rows * rb;
}

// ---------------------------------------------------------------- G9_RS_MTP & G9_RS_SHEXP sharding rules

// All-quant G9_RS_MTP: blk.>=n_layer routed experts and attn_output can be sharded for Q4_K, Q5_K, Q6_K, Q8_0.
inline bool q4_rs_mtp_type_ok(int ggml_type_id) {
    return ggml_type_id == Q4_GGML_Q4_K ||
           ggml_type_id == Q4_GGML_Q5_K ||
           ggml_type_id == Q4_GGML_Q6_K ||
           ggml_type_id == Q4_GGML_Q8_0;
}

// G9_RS_SHEXP: shared expert gate/up cut by output rows (dim=1, 512->256), down cut by input cols (dim=0, 512->256).
// Returns slice dim (0 or 1), or -1 if tensor is not a sharded shared-expert tensor.
inline int q4_rs_shexp_slice_dim(const char * name, int64_t ne0, int64_t ne1, int blck_size) {
    if (!name || blck_size <= 0) return -1;
    if (std::strstr(name, ".ffn_gate_shexp.weight") || std::strstr(name, ".ffn_up_shexp.weight")) {
        return (ne1 >= 128 && (ne1 % 128) == 0) ? 1 : -1;   // each card keeps >= 1 64-row v4 group
    }
    if (std::strstr(name, ".ffn_down_shexp.weight")) {
        return (ne0 >= 2 && (ne0 % 2) == 0 && ((ne0 / 2) % blck_size) == 0) ? 0 : -1;
    }
    return -1;
}

// Validate k_ffm / k_ffn high-quant (TG, TD) pair support in G9_RSPLIT=0,1.
// fcol = true means down matrix has K = FF/2 = 256, N = E = 2048.
inline bool q4_ffm_pair_supported(int tg, int td, bool fcol, int tu = -1) {
    if (!fcol) return false;
    if (tu < 0) tu = tg;
    if (tg == Q4_GGML_Q5_K && tu == Q4_GGML_Q8_0)
        return td == Q4_GGML_Q5_K || td == Q4_GGML_Q6_K || td == Q4_GGML_Q8_0;
    if (tg != tu) return false;
    if (tg == Q4_GGML_Q4_K && (td == Q4_GGML_Q5_K || td == Q4_GGML_Q6_K)) return true;
    if (tg == Q4_GGML_Q5_K && (td == Q4_GGML_Q5_K || td == Q4_GGML_Q6_K || td == Q4_GGML_Q8_0)) return true;
    if (tg == Q4_GGML_Q6_K && (td == Q4_GGML_Q6_K || td == Q4_GGML_Q8_0)) return true;
    if (tg == Q4_GGML_Q8_0 && (td == Q4_GGML_Q6_K || td == Q4_GGML_Q8_0)) return true;
    return false;
}

inline bool q4_ffn_pair_supported(int tg, int td, int tu = -1) {
    if (tu < 0) tu = tg;
    if (tg == Q4_GGML_Q5_K && tu == Q4_GGML_Q8_0)
        return td == Q4_GGML_Q5_K || td == Q4_GGML_Q6_K || td == Q4_GGML_Q8_0;
    if (tg != tu) return false;
    if (tg == Q4_GGML_Q8_0 && (td == Q4_GGML_Q8_0 || td == Q4_GGML_Q6_K)) return true;
    if (tg == Q4_GGML_Q5_K && td == Q4_GGML_Q8_0) return true;
    if (tg == Q4_GGML_Q6_K && (td == Q4_GGML_Q6_K || td == Q4_GGML_Q8_0)) return true;
    if (tg == Q4_GGML_Q4_K && (td == Q4_GGML_Q5_K || td == Q4_GGML_Q6_K)) return true;
    if (tg == Q4_GGML_Q5_K && (td == Q4_GGML_Q5_K || td == Q4_GGML_Q6_K)) return true;
    return false;
}

// Validate v4 layout geometry for Q8_0 / K-quant gate/up/down in q4_moe_rs().
struct Q4V4Geom {
    int type = 0;
    bool row = false;
    int64_t K = 0;
    int64_t N = 0;
    int64_t nsb_full = 0;
    int64_t rem = 0;
    int64_t W_tail = 0;
    int64_t n_rg = 0;
    int64_t n_mat = 1;
};

inline bool q4_rs_mat_ok(const Q4V4Geom & g, int64_t K_, int64_t N_, bool shared) {
    const int sb = g.type == Q4_GGML_Q8_0 ? 64 : g.type == Q4_GGML_Q6_K ? 512 : 256;
    const bool type_ok = g.type == Q4_GGML_Q8_0 ||
                         (!shared && (g.type == Q4_GGML_Q4_K || g.type == Q4_GGML_Q5_K || g.type == Q4_GGML_Q6_K));
    return !g.row && type_ok && g.K == K_ && g.N == N_ && g.rem == 0 &&
           g.nsb_full == K_ / sb && g.n_rg == N_ / 64 && (!shared || g.n_mat == 1);
}

inline bool q4_rs_down_ok(const Q4V4Geom & g, int64_t F, int64_t E, bool fcol) {
    if (!fcol) return q4_rs_mat_ok(g, F, E / 2, false);
    if (g.type == Q4_GGML_Q6_K) {
        return !g.row && g.K == F / 2 && g.N == E && g.nsb_full == 0 && g.rem == 1 &&
               g.W_tail == 53 && g.n_rg == E / 64;
    }
    return q4_rs_mat_ok(g, F / 2, E, false);
}

// ---------------------------------------------------------------- Direct BF16 Router (0.0 ULP exactness)

// Returns true iff every float32 value in [src, src + n) is an exact BF16 (lower 16 bits all zero).
inline bool q4_is_exact_bf16_f32(const float * src, size_t n) {
    if (!src) return false;
    uint32_t lo = 0u;
    for (size_t i = 0; i < n; ++i) {
        uint32_t bits = 0u;
        std::memcpy(&bits, src + i, sizeof(bits));
        lo |= bits & 0xFFFFu;
    }
    return lo == 0u;
}

// Packed BF16 router byte size for one layer: (ne + 1) rows * E * 2 bytes (256B-aligned).
// Row 0..ne-1 = ffn_gate_inp.weight; row ne = ffn_gate_inp_shexp.weight.
inline size_t q4_router_bf16_layer_bytes(int ne, int E) {
    return q4_align256((size_t) (ne + 1) * (size_t) E * 2u);
}

// Pack exact-BF16 FP32 router weights W[ne][E] and shared gate ws[E] into the lane-interleaved uint4 layout
// consumed by rs::ffn_router_<true>, k_q4_router_r5<true>, k_router_bf16, and k_router_gemm_bf16.
// Output has (ne + 1) * (E / 8) uint4s = (ne + 1) * (E / 2) uint32s.
// Returns false if any element has nonzero low 16 bits or E is not a multiple of 512.
inline bool q4_pack_router_bf16_host(const float * W, const float * ws, int ne, int E, uint32_t * dst_u32) {
    if (!W || !ws || !dst_u32 || ne <= 0 || E <= 0 || (E % 512) != 0) return false;
    uint32_t lo = 0u;
    const size_t row_u32 = (size_t) (E / 2);   // (E / 8) uint4s * 4 uint32s
    for (int n = 0; n <= ne; ++n) {
        const float * row = n < ne ? W + (size_t) n * (size_t) E : ws;
        uint32_t * out = dst_u32 + (size_t) n * row_u32;
        for (int k = 0; k < E / 512; ++k) {
            for (int lane = 0; lane < 64; ++lane) {
                uint32_t o[4];
                for (int h = 0; h < 4; ++h) {
                    const size_t idx = (size_t) ((2 * k + h / 2) * 256 + lane * 4 + 2 * (h % 2));
                    uint32_t b0 = 0u, b1 = 0u;
                    std::memcpy(&b0, row + idx,     sizeof(b0));
                    std::memcpy(&b1, row + idx + 1, sizeof(b1));
                    lo |= (b0 | b1) & 0xFFFFu;
                    o[h] = (b0 >> 16) | (b1 & 0xFFFF0000u);
                }
                const size_t dst_off = ((size_t) k * 64u + (size_t) lane) * 4u;
                out[dst_off + 0] = o[0];
                out[dst_off + 1] = o[1];
                out[dst_off + 2] = o[2];
                out[dst_off + 3] = o[3];
            }
        }
    }
    return lo == 0u;
}

// Host unpack of 4 consecutive float32 values starting at (row, col) (col % 4 == 0) from packed BF16 router buffer.
// Mirrors k_router_gemm_bf16's uint2 coalesced load.
inline void q4_unpack_router_bf16_4(const uint32_t * packed_u32, int E, int row, int col, float out4[4]) {
    const size_t row_u32 = (size_t) (E / 2);
    const int k    = col / 512;
    const int sub  = (col / 256) & 1;
    const int lane = (col % 256) / 4;
    const size_t base = (size_t) row * row_u32 + ((size_t) k * 64u + (size_t) lane) * 4u + (size_t) (sub * 2);
    const uint32_t p0 = packed_u32[base + 0];
    const uint32_t p1 = packed_u32[base + 1];
    const uint32_t b[4] = {p0 << 16, p0 & 0xFFFF0000u, p1 << 16, p1 & 0xFFFF0000u};
    for (int i = 0; i < 4; ++i) std::memcpy(&out4[i], &b[i], sizeof(float));
}

// ---------------------------------------------------------------- Phase-Aliased Qwen4 Scratch Arena Planner

struct Q4ScratchSpec {
    size_t NB            = 1024;
    size_t pm            = 1024;
    size_t NM            = 24;
    size_t BMAX          = 8;
    size_t E             = 2048;
    size_t HW            = 8192;
    size_t hc            = 4;
    size_t hc_rank       = 256;
    size_t F             = 512;
    size_t FX            = 512;
    size_t K_exp         = 8;
    size_t n_expert      = 256;
    size_t conv_dim      = 4096;   // per-card (halved under G9_RSPLIT)
    size_t ssm_inner     = 2048;   // per-card
    size_t key_dim       = 1024;   // per-card
    size_t ssm_v_heads   = 16;     // per-card
    size_t ssm_state     = 128;
    size_t n_head        = 8;      // per-card
    size_t n_head_kv     = 1;      // per-card
    size_t head_dim      = 256;
    size_t idx_heads     = 4;
    size_t idx_dim       = 128;
    size_t idx_pool      = 4;
    size_t idx_topk      = 2048;
    size_t n_ctx         = 1048576;
    size_t ap_nch        = 256;    // max(attn_nch(), kv_rotor ? KV_ROTOR_MAX_CHUNKS : 0)
    size_t qsa_qg        = 64;
    size_t qsa_ag        = 0;      // qsa_read_group() (0 for kv_rotor / kvq8)
    bool   rs            = true;
    bool   moe           = true;
    bool   gate_up_merged = false;
    bool   has_ple       = true;
    bool   idx_on        = true;
    bool   qsa_on        = true;
};

struct Q4Slice {
    size_t off   = 0;
    size_t bytes = 0;
};

// All phase-exclusive buffers in Qwen4-35B-A3B.
// Persistent cross-layer buffers (xn_, t_, q8_, q8b_, hres_, hinj_, pn_, pconv_, hbuf_, gsv_, qkvs_,
// hpend_, hcat_, mtpe_, cat_, logits_, etc.) are NEVER placed in this arena.
//
// Five mutually exclusive execution phases on stream st_:
//   Phase 0 (HC Mixer):  hxn_, hli_, hlo2_, hgate_
//   Phase 1 (PLE, L0):   pemb_, pkey_, pval_, pg_   (pn_ stays dedicated for ple_commit / pf_yield)
//   Phase 2a (GDN):      rsj_ (offset 0), qkv_, z_, gn_, gpf_
//   Phase 2b (Attn/QSA): rsj_ (offset 0), qg_, kk_, vv_, q_, gate_, ao_, kidx_, qir_, qiq_, qsc_, qsel_,
//                        sub-aliased(attn_part_, qpart_)
//   Phase 3 (MoE FFN):   mlog_, msel_, myq_, mg_, mu_, mhq_, mdn_, msh_, mrow_, fg_, fu_, fh_
struct Q4ScratchPlan {
    // Phase 0: HC mixer
    Q4Slice hxn, hli, hlo2, hgate;
    size_t phase0_bytes = 0;

    // Phase 1: PLE (excluding pn_)
    Q4Slice pemb, pkey, pval, pg;
    size_t phase1_bytes = 0;

    // Phase 2a: GDN
    Q4Slice rsj;   // shared at offset 0 of both Phase 2a and Phase 2b (never live outside GDN/Attn)
    Q4Slice qkv, z, gn, gpf;
    size_t phase2a_bytes = 0;

    // Phase 2b: Attn + QSA (attn_part and qpart sub-alias at identical offset: dense vs QSA never overlap)
    Q4Slice qg, kk, vv, q, gate, ao, kidx, qir, qiq, qsc, qsel, attn_part, qpart;
    size_t phase2b_bytes = 0;

    // Phase 3: MoE FFN (+ shared expert fg/fu/fh)
    Q4Slice mlog, msel, myq, mg, mu, mhq, mdn, msh, mrow, fg, fu, fh;
    size_t phase3_bytes = 0;

    size_t arena_bytes     = 0;
    size_t unaliased_bytes = 0;
    size_t saved_bytes     = 0;
};

inline Q4ScratchPlan q4_plan_scratch_arena(const Q4ScratchSpec & s) {
    Q4ScratchPlan P{};
    const size_t NB = s.NB;
    const size_t NMB = std::max(s.NM, s.BMAX);
    auto place = [](size_t & off, Q4Slice & sl, size_t bytes) {
        sl.off = bytes ? off : 0;
        sl.bytes = bytes;
        off += q4_align256(bytes);
    };

    // --- Phase 0: HC Mixer ---
    {
        size_t off = 0;
        const size_t NL = (s.hc_rank + s.hc + 63u) / 64u * 64u;
        place(off, P.hxn,   NB * s.HW * 4u);
        place(off, P.hli,   std::max(NB, 16u * NMB) * NL * 4u);
        place(off, P.hlo2,  NB * s.hc_rank * 4u);
        place(off, P.hgate, NB * s.HW * 4u);
        P.phase0_bytes = off;
    }

    // --- Phase 1: PLE (layer 0 only; pn_ stays dedicated) ---
    if (s.has_ple) {
        size_t off = 0;
        place(off, P.pemb, NB * s.E * 4u);
        place(off, P.pkey, NB * s.HW * 4u);
        place(off, P.pval, NB * s.E * 4u);
        place(off, P.pg,   NB * s.HW * 4u);
        P.phase1_bytes = off;
    }

    // Shared head-join buffer at offset 0 of both Phase 2a (GDN) and Phase 2b (Attn)
    const size_t rsj_bytes = s.rs ? NB * 2u * std::max(s.ssm_inner, s.n_head * s.head_dim) * 4u : 0u;
    P.rsj = {0u, rsj_bytes};
    const size_t rsj_end = q4_align256(rsj_bytes);

    // --- Phase 2a: GDN ---
    {
        size_t off = rsj_end;
        place(off, P.qkv, NB * s.conv_dim * 4u);
        place(off, P.z,   NB * s.ssm_inner * 4u);
        place(off, P.gn,  NB * std::max(s.ssm_inner, s.n_head * s.head_dim) * 4u);
        const size_t gpf_bytes = s.pm > 0
            ? s.pm * (2u * s.key_dim + 2u * s.ssm_v_heads * s.ssm_state + 2u * s.ssm_v_heads) * 4u
            : 0u;
        place(off, P.gpf, gpf_bytes);
        P.phase2a_bytes = off;
    }

    // --- Phase 2b: Attn + QSA ---
    {
        size_t off = rsj_end;
        place(off, P.qg,   NB * 2u * s.n_head * s.head_dim * 4u);
        place(off, P.kk,   NB * s.n_head_kv * s.head_dim * 4u);
        place(off, P.vv,   NB * s.n_head_kv * s.head_dim * 4u);
        place(off, P.q,    NB * s.n_head * s.head_dim * 4u);
        place(off, P.gate, NB * s.n_head * s.head_dim * 4u);
        place(off, P.ao,   NB * s.n_head * s.head_dim * 4u);
        if (s.idx_on) {
            place(off, P.kidx, NB * s.idx_dim * 4u);
        }
        const size_t ap_bytes = s.ap_nch * NMB * s.n_head * (s.head_dim + 2u) * 4u;
        size_t qp_bytes = 0u;
        if (s.qsa_on && s.idx_pool > 0) {
            const size_t nblk  = s.n_ctx / s.idx_pool + 1u;
            const size_t ldsc  = (nblk + 63u) / 64u * 64u;
            const size_t kb    = s.idx_topk / s.idx_pool;
            const size_t ldsel = kb + 4u;
            const size_t QG    = s.qsa_qg;
            const size_t AG    = s.qsa_ag;
            place(off, P.qir,  NB * s.idx_heads * s.idx_dim * 4u);
            place(off, P.qiq,  NB * s.idx_heads * s.idx_dim * 4u);
            place(off, P.qsc,  QG * ldsc * 4u);
            place(off, P.qsel, std::max(QG, AG) * ldsel * 4u);
            // QSA_NCH = 65, QS_ROW = 2310 (matches qwen4_qsa.inc / qwen4_qsread.inc)
            qp_bytes = std::max(size_t(65u) * QG * s.n_head * (s.head_dim + 2u) * 4u,
                                AG * s.n_head * size_t(2310u) * 4u);
        }
        // Dense attn_part_ and QSA qpart_ never overlap on stream st_: alias at the exact same offset!
        const size_t part_off = off;
        P.attn_part = {ap_bytes ? part_off : 0u, ap_bytes};
        P.qpart     = {qp_bytes ? part_off : 0u, qp_bytes};
        off += q4_align256(std::max(ap_bytes, qp_bytes));
        P.phase2b_bytes = off;
    }

    // --- Phase 3: MoE FFN ---
    {
        size_t off = 0;
        place(off, P.fg, NB * s.F * 4u);
        place(off, P.fu, NB * s.F * 4u);
        place(off, P.fh, NB * s.F * 4u);
        if (s.moe) {
            const size_t mrows_max = NB * s.K_exp + 7u * s.n_expert;
            place(off, P.mlog, NB * s.n_expert * 4u);
            place(off, P.msel, (2u * NB * s.K_exp + NB) * 4u + 64u);
            place(off, P.myq,  q4_q8_1_bytes((int64_t) (mrows_max * s.E)) + 64u);
            if (s.gate_up_merged) {
                place(off, P.mg, mrows_max * 2u * s.FX * 4u);
                P.mu = {0u, 0u};
            } else {
                place(off, P.mg, mrows_max * s.FX * 4u);
                place(off, P.mu, mrows_max * s.FX * 4u);
            }
            place(off, P.mhq,  q4_q8_1_bytes((int64_t) (mrows_max * s.FX)) + 64u);
            place(off, P.mdn,  mrows_max * s.E * 4u);
            place(off, P.msh,  NB * s.E * 4u);
            place(off, P.mrow, (7u * mrows_max + NB * s.K_exp + 4u) * 4u);
        }
        P.phase3_bytes = off;
    }

    P.arena_bytes = std::max({P.phase0_bytes, P.phase1_bytes, P.phase2a_bytes, P.phase2b_bytes, P.phase3_bytes});
    P.unaliased_bytes =
        P.hxn.bytes + P.hli.bytes + P.hlo2.bytes + P.hgate.bytes +
        P.pemb.bytes + P.pkey.bytes + P.pval.bytes + P.pg.bytes +
        P.rsj.bytes + P.qkv.bytes + P.z.bytes + P.gn.bytes + P.gpf.bytes +
        P.qg.bytes + P.kk.bytes + P.vv.bytes + P.q.bytes + P.gate.bytes + P.ao.bytes +
        P.kidx.bytes + P.qir.bytes + P.qiq.bytes + P.qsc.bytes + P.qsel.bytes +
        P.attn_part.bytes + P.qpart.bytes +
        P.fg.bytes + P.fu.bytes + P.fh.bytes +
        P.mlog.bytes + P.msel.bytes + P.myq.bytes + P.mg.bytes + P.mu.bytes +
        P.mhq.bytes + P.mdn.bytes + P.msh.bytes + P.mrow.bytes;
    P.saved_bytes = P.unaliased_bytes > P.arena_bytes ? (P.unaliased_bytes - P.arena_bytes) : 0u;
    return P;
}

// ---------------------------------------------------------------- Adaptive prefill chunk (pm_) sizing

struct Q4ChunkBudget {
    size_t free_vram_bytes  = 0;
    size_t reserve_bytes    = 0;
    size_t gemm_fixed_bytes = 0;   // GEMM fp16 weight slots (1 slot if G9_GEMM_1SLOT=1, else 2) + misc
    size_t dedicated_bytes  = 0;   // dedicated per-NB scratch (xn_, t_, q8_, q8b_, hres_, hinj_, pn_, hbuf_, hcat_)
    size_t scratch_bytes    = 0;   // aliased arena (or unaliased sum)
    size_t total_need_bytes = 0;
    int    chosen_pm        = 0;
};

// Estimate total Qwen4 prefill + runtime scratch bytes for candidate chunk size pm, and pick the largest
// power-of-two halving of req_pm (> 2 * NM) that fits within free_vram_bytes - reserve_bytes.
inline Q4ChunkBudget q4_choose_prefill_chunk(const Q4ScratchSpec & base_spec,
                                             const Q4VramTightCfg & cfg,
                                             int req_pm,
                                             size_t free_vram_bytes,
                                             size_t reserve_bytes,
                                             bool mtp_on,
                                             size_t n_vocab,
                                             size_t n_recr_layers,
                                             size_t extra_fixed_bytes = 0) {
    Q4ChunkBudget out{};
    out.free_vram_bytes = free_vram_bytes;
    out.reserve_bytes = reserve_bytes;
    if (req_pm <= 2 * (int) base_spec.NM) {
        out.chosen_pm = req_pm;
        return out;
    }
    const size_t FW = base_spec.moe
        ? std::max({base_spec.F, base_spec.conv_dim, 2u * base_spec.n_head * base_spec.head_dim})
        : base_spec.F;
    const size_t gemm_slots = cfg.gemm_1slot ? 1u : 2u;
    // GEMM fp16 weight staging slots + rocBLAS workspace (~64 MiB); no spurious 512 MiB fudge when aliasing is modeled explicitly
    const size_t gemm_fixed = gemm_slots * (2u * FW * base_spec.E * 2u) + (size_t(64) << 20) + extra_fixed_bytes;
    const size_t NMB = std::max(base_spec.NM, base_spec.BMAX);
    const size_t QK = std::max({base_spec.F, 2u * base_spec.E, base_spec.n_head * base_spec.head_dim, base_spec.HW});
    // Non-NB dedicated buffers (logits, gsv/qkvs, compact mtpe/cat)
    const size_t fixed_ded =
        NMB * n_vocab * 4u +
        n_recr_layers * base_spec.NM * (base_spec.key_dim + base_spec.ssm_v_heads * base_spec.ssm_state + 2u * base_spec.ssm_v_heads) * 4u +
        n_recr_layers * base_spec.NM * (base_spec.conv_dim + base_spec.ssm_inner) * 4u +
        (mtp_on ? (NMB * base_spec.E * 4u + NMB * base_spec.hc * 2u * base_spec.E * 4u + base_spec.HW * 4u + n_vocab * 4u) : 0u);

    int pm = req_pm;
    for (;;) {
        Q4ScratchSpec s = base_spec;
        s.pm = (size_t) pm;
        s.NB = std::max<size_t>(NMB, (size_t) pm);
        const Q4ScratchPlan plan = q4_plan_scratch_arena(s);
        const size_t scr = cfg.scratch_alias ? plan.arena_bytes : plan.unaliased_bytes;
        // Dedicated NB-scaled Qwen4 buffers: xn_, t_, q8_, q8b_, hres_, hinj_, pn_, hbuf_, hcat_ (no xres_ on Qwen4!)
        const size_t nb_ded =
            s.NB * (2u * s.E * 4u + 2u * q4_q8_1_bytes((int64_t) QK) +
                    3u * s.HW * 4u + (s.has_ple ? s.HW * 4u : 0u) + 2u * s.hc * 4u);
        const size_t total = gemm_fixed + fixed_ded + nb_ded + scr;
        out.gemm_fixed_bytes = gemm_fixed;
        out.dedicated_bytes  = fixed_ded + nb_ded;
        out.scratch_bytes    = scr;
        out.total_need_bytes = total;
        out.chosen_pm        = pm;
        if (total + reserve_bytes <= free_vram_bytes || pm / 2 <= 2 * (int) base_spec.NM) break;
        pm /= 2;
    }
    return out;
}

} // namespace g9
