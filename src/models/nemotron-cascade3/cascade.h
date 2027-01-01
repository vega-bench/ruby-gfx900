#pragma once
#include "cards.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef G9_CASCADE_HOST_ONLY
#include "ckpt.h"
#include "config.h"
#include "device.h"
#include "fit.h"
#include <functional>
#include <memory>
#endif

namespace g9 {

// ---- Cascade-3 30B-A3B geometry & host-only planning / speculation helpers (no HIP required)

constexpr int CASCADE_N_LAYER = 52;
constexpr int CASCADE_N_EMBD = 2688;
constexpr int CASCADE_N_VOCAB = 131072;
constexpr int CASCADE_N_SSM = 23;
constexpr int CASCADE_N_ATTN = 6;
constexpr int CASCADE_N_MOE = 23;
constexpr int CASCADE_HEAD_DIM = 128;
constexpr int CASCADE_N_Q_HEAD = 32;
constexpr int CASCADE_N_KV_HEAD = 2;
constexpr int CASCADE_GQA = 16;
constexpr int CASCADE_SSM_V_HEADS = 64;
constexpr int CASCADE_SSM_K_HEADS = 8;
constexpr int CASCADE_SSM_INNER = 4096;
constexpr int CASCADE_SSM_STATE = 128;
constexpr int CASCADE_SSM_CONV = 4;
constexpr int CASCADE_SSM_CONV_CH = 6144;
constexpr int CASCADE_SSM_IN_ROWS = 10304;
constexpr int CASCADE_N_EXPERT = 128;
constexpr int CASCADE_TOP_K = 6;
constexpr int CASCADE_EXPERT_FF = 1856;
constexpr int CASCADE_SHEXP_FF = 3712;
constexpr int CASCADE_CHUNK = 128;
constexpr int CASCADE_TIGHT_CHUNK = 64;
constexpr int CASCADE_SPEC_MAX = 16;
// Low-bit KV FP16 window: 8 attention sinks + 64 recent tokens in a 96-row ring (>= 64 + 16 spec rollback slack).
constexpr int CASCADE_KV_SINK = 8;
constexpr int CASCADE_KV_RECENT = 64;
constexpr int CASCADE_KV_RING = 96;
constexpr int CASCADE_KV_WIN_ROWS = CASCADE_KV_SINK + CASCADE_KV_RING; // 104 rows
constexpr int CASCADE_KV_SUBBATCH = 32;                                // <= CASCADE_KV_RING - CASCADE_KV_RECENT
constexpr int CASCADE_KV_ROTOR_STAGES = 4;                             // 4 butterfly stages mix 64 dims = 1 quant group
// Includes padded expert tiles, Q8 activations and the dense projection buffers.
constexpr size_t CASCADE_SCRATCH_BYTES = 56ull << 20;
constexpr size_t CASCADE_SSM_RECURRENT_FLOATS = 4096ull * 128 + 6144ull * 3; // 542,720 floats / SSM layer
constexpr size_t CASCADE_SSM_LAYER_BYTES = CASCADE_SSM_RECURRENT_FLOATS * 4; // 2,170,880 bytes / SSM layer
constexpr size_t CASCADE_ATTN_KV_PER_TOK = 512ull * 2;                       // 1,024 bytes / Attn layer / tok (K+V f16)
constexpr size_t CASCADE_VERIFY_LOGITS_BYTES = size_t(CASCADE_SPEC_MAX) * CASCADE_N_VOCAB * 4; // 8 MiB
constexpr size_t CASCADE_COMM_OVERHEAD_BYTES = 16ull << 20; // CommN mailboxes + channels for chunk*2688 fp32
constexpr size_t CASCADE_RESERVE_BYTES = 512ull << 20;
constexpr size_t CASCADE_TIGHT_RESERVE_BYTES = 160ull << 20;

enum class CascadeKvType : int { F16 = 0, Q8_0 = 1, ROTOR4 = 2 };

inline const char *cascade_kv_name(CascadeKvType t) {
    return t == CascadeKvType::ROTOR4 ? "rotor4" : (t == CascadeKvType::Q8_0 ? "q8_0" : "f16");
}

inline CascadeKvType cascade_parse_kv(const std::string &v) {
    if (v.empty() || v == "f16")
        return CascadeKvType::F16;
    if (v == "q8_0")
        return CascadeKvType::Q8_0;
    if (v == "rotor4")
        return CascadeKvType::ROTOR4;
    throw std::runtime_error("G9_KV=" + v + ": Cascade-3's KV cache is f16, q8_0 or rotor4");
}

constexpr size_t cascade_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

// Bytes per (token, KV head) row for D = 128 (matches kv_rotor_row_bytes in src/kernels/kv_rotor.h):
//   F16:    128 * 2 = 256 B
//   Q8_0:   128 + (128 / 64) * 4 = 136 B  (1.88x smaller)
//   ROTOR4:  64 + (128 / 64) * 4 =  72 B  (3.56x smaller)
constexpr size_t cascade_kv_row_bytes(CascadeKvType t) {
    return t == CascadeKvType::F16 ? 256u : (t == CascadeKvType::Q8_0 ? 136u : 72u);
}

// Bytes per Attention layer per token for `n_kvh` KV heads (K + V):
//   2 heads: F16 1,024 B, Q8_0 544 B, ROTOR4 288 B.
//   1 head (G9_RSPLIT): F16 512 B, Q8_0 272 B, ROTOR4 144 B.
constexpr size_t cascade_kv_per_tok_n(CascadeKvType t, int n_kvh) {
    return 2u * size_t(n_kvh) * cascade_kv_row_bytes(t);
}

constexpr size_t cascade_kv_per_tok(CascadeKvType t) { return cascade_kv_per_tok_n(t, CASCADE_N_KV_HEAD); }

// Fixed FP16 sink+recent window bytes per Attention layer half (kf or vf) for `n_kvh` heads:
//   2 heads: 104 * 2 * 128 * 2 = 53,248 B (total 106,496 B).
//   1 head:  104 * 1 * 128 * 2 = 26,624 B (total  53,248 B).
constexpr size_t cascade_kv_win_half_bytes_n(int n_kvh) {
    return size_t(CASCADE_KV_WIN_ROWS) * size_t(n_kvh) * size_t(CASCADE_HEAD_DIM) * 2u;
}

constexpr size_t cascade_kv_win_half_bytes() { return cascade_kv_win_half_bytes_n(CASCADE_N_KV_HEAD); }

constexpr size_t cascade_kv_window_bytes_n(CascadeKvType t, int n_kvh) {
    return t == CascadeKvType::F16 ? 0u : 2u * cascade_kv_win_half_bytes_n(n_kvh);
}

constexpr size_t cascade_kv_window_bytes(CascadeKvType t) { return cascade_kv_window_bytes_n(t, CASCADE_N_KV_HEAD); }

// Total device allocation bytes for one Attention layer at context length `ctx` with `n_kvh` KV heads.
constexpr size_t cascade_kv_layer_alloc_bytes_n(CascadeKvType t, int ctx, int n_kvh) {
    if (t == CascadeKvType::F16)
        return size_t(ctx) * cascade_kv_per_tok_n(CascadeKvType::F16, n_kvh);
    const size_t q_half = cascade_align256(size_t(ctx) * size_t(n_kvh) * cascade_kv_row_bytes(t));
    return 2u * q_half + cascade_kv_window_bytes_n(t, n_kvh);
}

constexpr size_t cascade_kv_layer_alloc_bytes(CascadeKvType t, int ctx) {
    return cascade_kv_layer_alloc_bytes_n(t, ctx, CASCADE_N_KV_HEAD);
}

// Minimum exact scratch bytes needed by Cascade::forward() for a given effective chunk size C in [16, 128].
constexpr size_t cascade_scratch_min_bytes(int eff_chunk) {
    const size_t c = size_t(eff_chunk);
    const size_t padded = c * 6u + 128u * 7u;
    return (131072u + c * (3u * 2688u + 10304u + 4096u + 18u) + padded * (1856u + 2688u + 756u + 5u) + 2u) * 4u;
}

// Allocated scratch bytes for a given effective chunk size:
//   chunk=128 -> 56 MiB (historical constant)
//   chunk=64  -> 32 MiB (min 31.89 MiB; saves 24 MiB/card under G9_VRAM_TIGHT=1)
//   chunk=32  -> 26 MiB (min 25.26 MiB; saves 30 MiB/card)
//   chunk=16  -> 22 MiB (min 21.95 MiB; saves 34 MiB/card)
constexpr size_t cascade_scratch_bytes(int eff_chunk) {
    if (eff_chunk >= CASCADE_CHUNK)
        return CASCADE_SCRATCH_BYTES;
    const size_t min_b = cascade_scratch_min_bytes(eff_chunk);
    constexpr size_t MiB = 1ull << 20;
    return ((min_b + MiB - 1u) / MiB) * MiB;
}

static_assert(cascade_scratch_bytes(128) == CASCADE_SCRATCH_BYTES);
static_assert(cascade_scratch_bytes(128) >= cascade_scratch_min_bytes(128));
static_assert(cascade_scratch_bytes(64) == (32ull << 20));
static_assert(cascade_scratch_bytes(64) >= cascade_scratch_min_bytes(64));
static_assert(cascade_scratch_bytes(32) >= cascade_scratch_min_bytes(32));
static_assert(cascade_scratch_bytes(16) >= cascade_scratch_min_bytes(16));

// ---- Environment configuration helpers (pure C++17, host-testable) ----

inline bool cascade_vram_tight_env() {
    const char *e = std::getenv("G9_VRAM_TIGHT");
    return e && *e && std::atoi(e) != 0;
}

// Default ON (1): keeps token_embd.weight in zero-copy pinned mapped host RAM (saves 231-357 MiB VRAM on Stage 0).
inline bool cascade_host_embd_env() {
    const char *e = std::getenv("G9_CASCADE_HOST_EMBD");
    if (e && *e)
        return std::atoi(e) != 0;
    return true;
}

// Default OFF (0), auto-ON when G9_VRAM_TIGHT=1: keeps SSM state_bak in pinned host RAM (saves ~25 MiB/card).
inline bool cascade_host_bak_env() {
    const char *e = std::getenv("G9_CASCADE_HOST_BAK");
    if (e && *e)
        return std::atoi(e) != 0;
    return cascade_vram_tight_env();
}

// Default 512 MiB, or 160 MiB when G9_VRAM_TIGHT=1; explicit G9_CASCADE_RESERVE_MB always wins.
inline uint64_t cascade_reserve_bytes_env() {
    const char *e = std::getenv("G9_CASCADE_RESERVE_MB");
    if (e && *e) {
        const int mb = std::atoi(e);
        return mb > 0 ? (uint64_t(mb) << 20) : 0ull;
    }
    return cascade_vram_tight_env() ? CASCADE_TIGHT_RESERVE_BYTES : CASCADE_RESERVE_BYTES;
}

// Default 128, or 64 when G9_VRAM_TIGHT=1; explicit G9_CASCADE_CHUNK clamped to [CASCADE_SPEC_MAX, CASCADE_CHUNK].
inline int cascade_chunk_env() {
    const char *e = std::getenv("G9_CASCADE_CHUNK");
    if (e && *e)
        return std::max(CASCADE_SPEC_MAX, std::min(CASCADE_CHUNK, std::atoi(e)));
    return cascade_vram_tight_env() ? CASCADE_TIGHT_CHUNK : CASCADE_CHUNK;
}

inline CascadeKvType cascade_kv_env() {
    const char *e = std::getenv("G9_KV");
    return (e && *e) ? cascade_parse_kv(e) : CascadeKvType::F16;
}

// Default ON (1) under G9_RSPLIT: shards output.weight rows evenly across ranks (halves lm_head compute & VRAM).
inline bool cascade_rs_lm_env() {
    const char *e = std::getenv("G9_CASCADE_RS_LM");
    if (e && *e)
        return std::atoi(e) != 0;
    return true;
}

// Default OFF (0): opt-in auto-selection of G9_RSPLIT across visible cards when single card cannot fit.
inline bool cascade_auto_rsplit_env() {
    const char *e = std::getenv("G9_CASCADE_AUTO_RSPLIT");
    return e && *e && std::atoi(e) != 0;
}

// ---- Parallel Tensor-Split (G9_RSPLIT) Geometry & Block-Aligned Sharding (pure C++17, host-testable) ----

struct CascadeSliceRange {
    int64_t off = 0;
    int64_t len = 0;
};

// Cascade-3 parallel tensor-split supports power-of-2 rank counts R in {2, 4, 8}
// (dividing 32 Q heads, 64 SSM v-heads, 8 SSM k-heads, 4096 inner, 131072 vocab; 2 KV heads replicated for R >= 4).
inline bool cascade_rs_valid_ranks(int n_ranks) { return n_ranks == 2 || n_ranks == 4 || n_ranks == 8; }

// Returns the alignment quantum A (multiple of 32 for q8_1 and multiple of `blck` for ggml quant blocks) used to
// partition a dimension `dim` across `n_ranks` cards. Prefers 64-element alignment (exact v4 64-row groups and exact
// affine_dot 64-row expert stride with zero padding waste) whenever blck <= 64 and dim / 64 >= n_ranks.
// Returns 0 if `dim` cannot be legally block-aligned across `n_ranks` for quant block size `blck`.
inline int64_t cascade_rs_align(int64_t blck, int64_t dim, int n_ranks) {
    if (blck <= 0 || dim <= 0 || n_ranks < 1)
        return 0;
    if (n_ranks == 1)
        return (dim % blck == 0) ? blck : 0;
    if (dim % blck != 0)
        return 0;
    // q8_1 activation blocks are 32 elements, so K-sliced quantized tensors require multiple of lcm(32, blck).
    int64_t min_a = blck;
    if (min_a < 32)
        min_a = 32;
    else if (min_a % 32 != 0)
        return 0;
    // Prefer 64-row v4 group alignment when feasible.
    if (min_a <= 64 && (64 % min_a == 0) && (dim % 64 == 0) && (dim / 64 >= n_ranks))
        return 64;
    if ((dim % min_a == 0) && (dim / min_a >= n_ranks))
        return min_a;
    return 0;
}

// Partitions [0, dim) into `n_ranks` contiguous, disjoint, `align`-aligned ranges.
// `rot` rotates which ranks receive the (units % n_ranks) extra alignment units across layers,
// keeping per-card VRAM balanced to within 1 alignment unit (~32 MiB on 2x MI25 for 23 MoE layers).
inline CascadeSliceRange cascade_rs_range(int64_t dim, int rank, int n_ranks, int64_t align, int rot = 0) {
    if (n_ranks < 1 || rank < 0 || rank >= n_ranks)
        throw std::invalid_argument("Cascade RSPLIT: invalid rank");
    if (n_ranks == 1)
        return {0, dim};
    if (align <= 0 || dim <= 0 || (dim % align) != 0)
        throw std::invalid_argument("Cascade RSPLIT: dimension not aligned to block quantum");
    const int64_t units = dim / align;
    if (units < n_ranks)
        throw std::invalid_argument("Cascade RSPLIT: too few alignment units for rank count");
    const int64_t q = units / n_ranks;
    const int64_t rem = units % n_ranks;
    const int r0 = ((rot % n_ranks) + n_ranks) % n_ranks;
    auto rank_units = [&](int r) -> int64_t {
        const int slot = (r + r0) % n_ranks;
        return q + (slot < rem ? 1 : 0);
    };
    int64_t off_u = 0;
    for (int r = 0; r < rank; ++r)
        off_u += rank_units(r);
    return {off_u * align, rank_units(rank) * align};
}

// Exact Mamba-2 SSM layer shard descriptor for rank `rank` of `n_ranks` (1 = full, or 2/4/8).
// ssm_in.weight [2688, 10304] packs 5 concatenated sections: z[4096], x[4096], B[1024], C[1024], dt[64].
// ssm_conv1d.{weight,bias} pack 3 concatenated sections: x[4096], B[1024], C[1024].
// Zero communication occurs inside conv, scan, or groupNorm; ssm_out [4096, 2688] shards K = 4096/R -> 1 allreduce.
struct CascadeSsmSlice {
    int rank = 0;
    int n_ranks = 1;
    int v_heads = CASCADE_SSM_V_HEADS;
    int k_heads = CASCADE_SSM_K_HEADS;
    int inner = CASCADE_SSM_INNER;
    int bc_dim = CASCADE_SSM_K_HEADS * CASCADE_SSM_STATE; // 1024 / R
    int conv_ch = CASCADE_SSM_CONV_CH;                    // 6144 / R
    int in_rows = CASCADE_SSM_IN_ROWS;                    // 10304 / R
    size_t recurrent_floats = CASCADE_SSM_RECURRENT_FLOATS;
    size_t state_bytes = CASCADE_SSM_LAYER_BYTES;
    CascadeSliceRange in_sec[5];   // z, x, B, C, dt row ranges in [0, 10304)
    CascadeSliceRange conv_sec[3]; // x, B, C channel ranges in [0, 6144)
    CascadeSliceRange head_rng;    // [r*v_heads, v_heads) in [0, 64) for ssm_a, ssm_d, ssm_dt.bias
    CascadeSliceRange norm_rng;    // [r*inner, inner) in [0, 4096) for ssm_norm.weight (512 * k_heads)
    CascadeSliceRange out_k_rng;   // [r*inner, inner) in [0, 4096) for ssm_out.weight dim 0
};

inline CascadeSsmSlice cascade_ssm_slice(int rank, int n_ranks) {
    if (n_ranks != 1 && !cascade_rs_valid_ranks(n_ranks))
        throw std::invalid_argument("Cascade RSPLIT: unsupported rank count for SSM");
    if (rank < 0 || rank >= n_ranks)
        throw std::invalid_argument("Cascade RSPLIT: SSM rank out of range");
    CascadeSsmSlice s;
    s.rank = rank;
    s.n_ranks = n_ranks;
    s.v_heads = CASCADE_SSM_V_HEADS / n_ranks;
    s.k_heads = CASCADE_SSM_K_HEADS / n_ranks;
    s.inner = CASCADE_SSM_INNER / n_ranks;
    s.bc_dim = (CASCADE_SSM_K_HEADS * CASCADE_SSM_STATE) / n_ranks;
    s.conv_ch = CASCADE_SSM_CONV_CH / n_ranks;
    s.in_rows = CASCADE_SSM_IN_ROWS / n_ranks;
    s.recurrent_floats = size_t(s.inner) * CASCADE_SSM_STATE + size_t(s.conv_ch) * 3u;
    s.state_bytes = s.recurrent_floats * 4u;
    // ssm_in [0..4096)=z, [4096..8192)=x, [8192..9216)=B, [9216..10240)=C, [10240..10304)=dt
    s.in_sec[0] = {int64_t(rank) * s.inner, s.inner};
    s.in_sec[1] = {4096 + int64_t(rank) * s.inner, s.inner};
    s.in_sec[2] = {8192 + int64_t(rank) * s.bc_dim, s.bc_dim};
    s.in_sec[3] = {9216 + int64_t(rank) * s.bc_dim, s.bc_dim};
    s.in_sec[4] = {10240 + int64_t(rank) * s.v_heads, s.v_heads};
    // ssm_conv1d [0..4096)=x, [4096..5120)=B, [5120..6144)=C
    s.conv_sec[0] = {int64_t(rank) * s.inner, s.inner};
    s.conv_sec[1] = {4096 + int64_t(rank) * s.bc_dim, s.bc_dim};
    s.conv_sec[2] = {5120 + int64_t(rank) * s.bc_dim, s.bc_dim};
    s.head_rng = {int64_t(rank) * s.v_heads, s.v_heads};
    s.norm_rng = {int64_t(rank) * s.inner, s.inner};
    s.out_k_rng = {int64_t(rank) * s.inner, s.inner};
    return s;
}

// Exact Attention layer shard descriptor for rank `rank` of `n_ranks` (1 = full, or 2/4/8).
// Under R=2: 16 Q heads + 1 KV head/rank (halves KV VRAM across f16, q8_0, rotor4).
// Under R=4,8: 8 or 4 Q heads + 1 KV head/rank (kv_rep = R/2 neighbouring ranks hold the same global KV head).
struct CascadeAttnSlice {
    int rank = 0;
    int n_ranks = 1;
    int n_q_loc = CASCADE_N_Q_HEAD;
    int q_dim_loc = CASCADE_N_Q_HEAD * CASCADE_HEAD_DIM;
    int n_kvh_loc = CASCADE_N_KV_HEAD;
    int kv_dim_loc = CASCADE_N_KV_HEAD * CASCADE_HEAD_DIM;
    int kv_rep = 1;
    int kvh_global = 0; // global KV head index of local head 0 (preserves exact rotor4/q8_0 rotation seeds!)
    CascadeSliceRange q_rows;
    CascadeSliceRange kv_rows;
    CascadeSliceRange out_k_rng;
};

inline CascadeAttnSlice cascade_attn_slice(int rank, int n_ranks) {
    if (n_ranks != 1 && !cascade_rs_valid_ranks(n_ranks))
        throw std::invalid_argument("Cascade RSPLIT: unsupported rank count for Attention");
    if (rank < 0 || rank >= n_ranks)
        throw std::invalid_argument("Cascade RSPLIT: Attention rank out of range");
    CascadeAttnSlice a;
    a.rank = rank;
    a.n_ranks = n_ranks;
    a.n_q_loc = CASCADE_N_Q_HEAD / n_ranks;
    a.q_dim_loc = a.n_q_loc * CASCADE_HEAD_DIM;
    if (n_ranks == 1) {
        a.n_kvh_loc = CASCADE_N_KV_HEAD;
        a.kv_rep = 1;
        a.kvh_global = 0;
    } else {
        a.n_kvh_loc = 1;
        a.kv_rep = n_ranks / CASCADE_N_KV_HEAD; // 1 for R=2, 2 for R=4, 4 for R=8
        a.kvh_global = rank / a.kv_rep;
    }
    a.kv_dim_loc = a.n_kvh_loc * CASCADE_HEAD_DIM;
    a.q_rows = {int64_t(rank) * a.q_dim_loc, a.q_dim_loc};
    a.kv_rows = {int64_t(a.kvh_global) * CASCADE_HEAD_DIM, a.kv_dim_loc};
    a.out_k_rng = {int64_t(rank) * a.q_dim_loc, a.q_dim_loc};
    return a;
}

// Exact MoE layer shard descriptor for MoE layer index `moe_idx` in [0, 23), rank `rank` of `n_ranks`.
// Splits expert_ff=1856 (29 * 64) and shared_ff=3712 (58 * 64) along 64-element v4-group boundaries (or quant blck),
// alternating (960, 896) across the 23 MoE layers on R=2 so VRAM balances to within 32 MiB and every active expert
// runs 100% statically on both cards (~1.93x decode bandwidth, 0 dynamic imbalance, 100% HIP-graph safe).
struct CascadeMoeSlice {
    int moe_idx = 0;
    int rank = 0;
    int n_ranks = 1;
    int64_t exp_align = 64;
    int64_t shexp_align = 64;
    CascadeSliceRange exp_rng;   // dim 1 of ffn_up_exps, dim 0 of ffn_down_exps in [0, 1856)
    CascadeSliceRange shexp_rng; // dim 1 of ffn_up_shexp, dim 0 of ffn_down_shexp in [0, 3712)
};

inline CascadeMoeSlice cascade_moe_slice(int moe_idx, int rank, int n_ranks, int64_t exp_down_blck = 32,
                                         int64_t shexp_down_blck = 32) {
    if (n_ranks != 1 && !cascade_rs_valid_ranks(n_ranks))
        throw std::invalid_argument("Cascade RSPLIT: unsupported rank count for MoE");
    if (rank < 0 || rank >= n_ranks)
        throw std::invalid_argument("Cascade RSPLIT: MoE rank out of range");
    CascadeMoeSlice m;
    m.moe_idx = moe_idx;
    m.rank = rank;
    m.n_ranks = n_ranks;
    if (n_ranks == 1) {
        m.exp_align = exp_down_blck;
        m.shexp_align = shexp_down_blck;
        m.exp_rng = {0, CASCADE_EXPERT_FF};
        m.shexp_rng = {0, CASCADE_SHEXP_FF};
        return m;
    }
    m.exp_align = cascade_rs_align(exp_down_blck, CASCADE_EXPERT_FF, n_ranks);
    if (m.exp_align <= 0)
        throw std::invalid_argument("Cascade RSPLIT: ffn_down_exps block size " + std::to_string(exp_down_blck) +
                                    " cannot partition expert_ff=1856 across " + std::to_string(n_ranks) + " ranks");
    m.shexp_align = cascade_rs_align(shexp_down_blck, CASCADE_SHEXP_FF, n_ranks);
    if (m.shexp_align <= 0)
        throw std::invalid_argument("Cascade RSPLIT: ffn_down_shexp block size " + std::to_string(shexp_down_blck) +
                                    " cannot partition shared_ff=3712 across " + std::to_string(n_ranks) + " ranks");
    m.exp_rng = cascade_rs_range(CASCADE_EXPERT_FF, rank, n_ranks, m.exp_align, moe_idx);
    m.shexp_rng = cascade_rs_range(CASCADE_SHEXP_FF, rank, n_ranks, m.shexp_align, moe_idx);
    return m;
}

inline constexpr char CASCADE_LAYER_PATTERN[CASCADE_N_LAYER + 1] =
    "SESESAESESESAESESESAESESESAESESESAESESESESAESESESESE";

struct CascadeLayerCost {
    char kind = 0;            // 'S' (Mamba-2 SSM), 'E' (128-expert MoE), 'A' (Attention)
    uint64_t weight_bytes = 0;
    uint64_t state_bytes = 0; // CASCADE_SSM_LAYER_BYTES for 'S', else 0
    uint64_t kv_per_tok = 0;  // CASCADE_ATTN_KV_PER_TOK for 'A', else 0
};

struct CascadeStagePlan {
    int stage = 0;
    int dev = 0;
    int lo = 0, hi = 0; // owns layers [lo, hi)
    int n_ssm = 0, n_attn = 0, n_moe = 0;
    int n_kvh_loc = CASCADE_N_KV_HEAD; // 2 for pipeline/1-card, 1 for G9_RSPLIT
    int vocab_off = 0;                 // sharded LM-head row offset (0 unless rs_lm)
    int vocab_loc = CASCADE_N_VOCAB;   // local LM-head row count (131072/R when rs_lm, 0 if !has_head)
    bool has_embed = false;            // stage 0 (or all ranks under G9_RSPLIT)
    bool has_head = false;             // last stage (or all ranks when rs_lm, or rank 0 when !rs_lm)
    bool host_embed = false;           // keeps token_embd.weight in pinned mapped host RAM (0 VRAM)
    bool host_state_bak = false;       // state_bak kept in pinned host RAM (0 VRAM)
    CascadeKvType kv_type = CascadeKvType::F16;
    uint64_t weights = 0;
    uint64_t state_bytes = 0;
    uint64_t state_bak_bytes = 0;
    uint64_t kv_per_tok = 0;
    uint64_t kv_window_bytes = 0; // fixed FP16 sink+recent window across stage's attention layers
    uint64_t scratch = 0;
    uint64_t reserve = 0;
    uint64_t free_bytes = 0;
    uint64_t total_bytes = 0;
    int max_ctx = 0;
    bool fits = true;

    uint64_t fixed_bytes() const {
        return weights + state_bytes + state_bak_bytes + kv_window_bytes + scratch + reserve;
    }
    uint64_t need_bytes(int ctx) const { return fixed_bytes() + uint64_t(std::max(0, ctx)) * kv_per_tok; }
};

struct CascadeSplitPlan {
    std::vector<int> devs;
    std::vector<int> cuts; // devs.size() - 1 cut points (empty for 1 card or rsplit)
    std::vector<CascadeStagePlan> stages;
    bool rsplit = false;       // true: parallel tensor-split (G9_RSPLIT); false: 1-card or pipeline (G9_SPLIT)
    bool rs_lm = false;        // true: sharded output.weight across ranks (G9_CASCADE_RS_LM=1 under G9_RSPLIT)
    bool explicit_cuts = false;
    bool host_embd = false;
    bool host_state_bak = false;
    CascadeKvType kv_type = CascadeKvType::F16;
    int eff_chunk = CASCADE_CHUNK;
    int max_ctx = 0;
    int tight_stage = 0;
    bool fits = true;
};

struct CascadePlanOpts {
    int want_ctx = 0; // 0: maximize ctx; >0: check fit for want_ctx
    int ctx_cap = 1048576;
    uint64_t scratch_bytes = CASCADE_SCRATCH_BYTES;
    uint64_t reserve_bytes = CASCADE_RESERVE_BYTES;
    bool spec_buffers = true;
    bool host_embd = false;      // true: token_embd.weight in pinned mapped host RAM (0 VRAM)
    bool host_state_bak = false; // true: state_bak in pinned host RAM (0 VRAM on all stages/ranks)
    bool rs_lm = true;           // true: shard output.weight rows across ranks under G9_RSPLIT
    CascadeKvType kv_type = CascadeKvType::F16;
    int eff_chunk = CASCADE_CHUNK;
};

inline CascadePlanOpts cascade_plan_opts_from_env(int want_ctx = 0, int ctx_cap = 1048576) {
    CascadePlanOpts opts;
    opts.want_ctx = want_ctx;
    opts.ctx_cap = ctx_cap;
    opts.host_embd = cascade_host_embd_env();
    opts.host_state_bak = cascade_host_bak_env();
    opts.rs_lm = cascade_rs_lm_env();
    opts.kv_type = cascade_kv_env();
    opts.eff_chunk = cascade_chunk_env();
    opts.scratch_bytes = cascade_scratch_bytes(opts.eff_chunk);
    opts.reserve_bytes = cascade_reserve_bytes_env();
    opts.spec_buffers = true;
    return opts;
}

inline int cascade_stage_max_ctx(uint64_t free_b, uint64_t fixed_b, uint64_t kv_per_tok, int ctx_cap) {
    if (free_b == 0)
        return ctx_cap; // unconstrained offline balance mode
    if (fixed_b >= free_b)
        return 0;
    const uint64_t room = free_b - fixed_b;
    if (kv_per_tok == 0)
        return ctx_cap;
    const uint64_t raw = std::min<uint64_t>(uint64_t(ctx_cap), room / kv_per_tok);
    return int((raw / 256) * 256);
}

// Plans a 1..8 stage pipeline split of Cascade-3's 52 layers.
// - S == 1: single-card passthrough [0, 52).
// - explicit_cuts non-empty: validates exact S - 1 strictly increasing layer cuts in [1, 51].
// - explicit_cuts empty (S >= 2): 3-pass DP maximizing bottleneck max_ctx, then maximizing bottleneck VRAM slack
//   (balancing weights on homogeneous cards and proportionally sizing for heterogeneous VRAM), then minimizing
//   slack variance across all stages.
inline CascadeSplitPlan plan_cascade_split(const std::vector<int> &devs, const std::vector<int> &explicit_cuts,
                                           const std::vector<CascadeLayerCost> &layers, uint64_t embed_bytes,
                                           uint64_t head_bytes, const std::vector<uint64_t> &card_free,
                                           const std::vector<uint64_t> &card_total,
                                           const CascadePlanOpts &opts = {}) {
    const int L = int(layers.size());
    const int S = int(devs.size());
    if (L != CASCADE_N_LAYER)
        throw std::invalid_argument("Cascade planner: expected 52 layers");
    if (S < 1 || S > G9_MAX_CARDS || S > L)
        throw std::invalid_argument("Cascade planner: invalid stage count");
    if (!card_free.empty() && int(card_free.size()) != S)
        throw std::invalid_argument("Cascade planner: card_free size mismatch");
    if (!card_total.empty() && int(card_total.size()) != S)
        throw std::invalid_argument("Cascade planner: card_total size mismatch");

    // Prefix sums for O(1) stage evaluation.
    const uint64_t vram_embed_bytes = opts.host_embd ? 0ull : embed_bytes;
    const uint64_t win_per_attn = cascade_kv_window_bytes(opts.kv_type);
    std::vector<uint64_t> pw(L + 1, 0), ps(L + 1, 0), pk(L + 1, 0);
    std::vector<int> nssm(L + 1, 0), nattn(L + 1, 0), nmoe(L + 1, 0);
    for (int i = 0; i < L; ++i) {
        pw[i + 1] = pw[i] + layers[i].weight_bytes;
        ps[i + 1] = ps[i] + layers[i].state_bytes;
        const uint64_t layer_kv = (layers[i].kind == 'A' && opts.kv_type != CascadeKvType::F16)
                                      ? cascade_kv_per_tok(opts.kv_type)
                                      : layers[i].kv_per_tok;
        pk[i + 1] = pk[i] + layer_kv;
        nssm[i + 1] = nssm[i] + (layers[i].kind == 'S' ? 1 : 0);
        nattn[i + 1] = nattn[i] + (layers[i].kind == 'A' ? 1 : 0);
        nmoe[i + 1] = nmoe[i] + (layers[i].kind == 'E' ? 1 : 0);
    }

    // Divide a card's free VRAM evenly when G9_ALLOW_DUP_DEVS puts multiple stages on the same card.
    std::vector<uint64_t> stage_free(S, 0), stage_total(S, 0);
    bool any_free = false;
    for (int s = 0; s < S; ++s) {
        const int dup = int(std::count(devs.begin(), devs.end(), devs[s]));
        stage_free[s] = card_free.empty() ? 0 : card_free[s] / uint64_t(std::max(1, dup));
        stage_total[s] = card_total.empty() ? 0 : card_total[s];
        if (stage_free[s] > 0)
            any_free = true;
    }

    auto make_stage = [&](int s, int lo, int hi) -> CascadeStagePlan {
        CascadeStagePlan st;
        st.stage = s;
        st.dev = devs[s];
        st.lo = lo;
        st.hi = hi;
        st.n_ssm = nssm[hi] - nssm[lo];
        st.n_attn = nattn[hi] - nattn[lo];
        st.n_moe = nmoe[hi] - nmoe[lo];
        st.has_embed = (s == 0);
        st.has_head = (s == S - 1);
        st.n_kvh_loc = CASCADE_N_KV_HEAD;
        st.vocab_off = 0;
        st.vocab_loc = st.has_head ? CASCADE_N_VOCAB : 0;
        st.host_embed = st.has_embed && opts.host_embd;
        st.host_state_bak = opts.spec_buffers && opts.host_state_bak;
        st.kv_type = opts.kv_type;
        st.weights = (pw[hi] - pw[lo]) + (st.has_embed ? vram_embed_bytes : 0) + (st.has_head ? head_bytes : 0);
        st.state_bytes = ps[hi] - ps[lo];
        st.state_bak_bytes = (opts.spec_buffers && !opts.host_state_bak) ? st.state_bytes : 0;
        st.kv_per_tok = pk[hi] - pk[lo];
        st.kv_window_bytes = uint64_t(st.n_attn) * win_per_attn;
        st.scratch = opts.scratch_bytes + (st.has_head && opts.spec_buffers ? CASCADE_VERIFY_LOGITS_BYTES : 0) +
                     (S > 1 ? CASCADE_COMM_OVERHEAD_BYTES : 0);
        st.reserve = opts.reserve_bytes;
        st.free_bytes = stage_free[s];
        st.total_bytes = stage_total[s];
        st.max_ctx = cascade_stage_max_ctx(st.free_bytes, st.fixed_bytes(), st.kv_per_tok, opts.ctx_cap);
        if (st.free_bytes == 0) {
            st.fits = true;
        } else if (opts.want_ctx > 0) {
            st.fits = st.need_bytes(opts.want_ctx) <= st.free_bytes;
        } else {
            st.fits = st.max_ctx >= 256;
        }
        return st;
    };

    CascadeSplitPlan out;
    out.devs = devs;
    out.host_embd = opts.host_embd;
    out.host_state_bak = opts.host_state_bak;
    out.kv_type = opts.kv_type;
    out.eff_chunk = opts.eff_chunk;

    if (S == 1) {
        if (!explicit_cuts.empty())
            throw std::invalid_argument("Cascade planner: single-card mode takes no layer cuts");
        out.stages.push_back(make_stage(0, 0, L));
    } else if (!explicit_cuts.empty()) {
        if (int(explicit_cuts.size()) != S - 1)
            throw std::invalid_argument("Cascade planner: explicit cuts count must equal stages - 1");
        for (int i = 0; i < S - 1; ++i) {
            if (explicit_cuts[i] < (i ? explicit_cuts[i - 1] + 1 : 1) || explicit_cuts[i] >= L)
                throw std::invalid_argument("Cascade planner: explicit cuts must strictly increase within [1, 51]");
        }
        out.explicit_cuts = true;
        out.cuts = explicit_cuts;
        for (int s = 0; s < S; ++s) {
            const int lo = s ? explicit_cuts[s - 1] : 0;
            const int hi = s == S - 1 ? L : explicit_cuts[s];
            out.stages.push_back(make_stage(s, lo, hi));
        }
    } else {
        // Virtual uniform budget when card_free is all 0 (weight-only offline balancing).
        const uint64_t total_fixed_est =
            pw[L] + vram_embed_bytes + head_bytes +
            ((opts.spec_buffers && !opts.host_state_bak) ? 2 : 1) * ps[L] +
            uint64_t(nattn[L]) * win_per_attn +
            uint64_t(S) * (opts.scratch_bytes + opts.reserve_bytes + CASCADE_COMM_OVERHEAD_BYTES) +
            CASCADE_VERIFY_LOGITS_BYTES +
            uint64_t(std::max(0, opts.want_ctx)) * pk[L];
        const uint64_t virt_budget = total_fixed_est + (1ull << 30);

        auto stage_slack = [&](const CascadeStagePlan &st) -> int64_t {
            const uint64_t budget = any_free ? st.free_bytes : virt_budget;
            const uint64_t need = st.need_bytes(opts.want_ctx);
            return int64_t(budget) - int64_t(need);
        };

        auto at = [&](int s, int h) -> size_t { return size_t(s) * size_t(L + 1) + size_t(h); };
        auto for_each_span = [&](const auto &fn) {
            for (int s = 0; s < S; ++s) {
                const int h_lo = (s == S - 1) ? L : (s + 1);
                const int h_hi = L - (S - 1 - s);
                for (int h = h_lo; h <= h_hi; ++h) {
                    const int l_lo = s ? s : 0;
                    const int l_hi = s ? h : 1;
                    for (int l = l_lo; l < l_hi; ++l)
                        fn(s, l, h);
                }
            }
        };

        // Pass 1: maximize bottleneck stage max_ctx (or feasibility of want_ctx).
        std::vector<int> dp_ctx(size_t(S) * size_t(L + 1), -1);
        for_each_span([&](int s, int l, int h) {
            const CascadeStagePlan st = make_stage(s, l, h);
            const int metric = (opts.want_ctx > 0 && any_free) ? (st.fits ? 1 : 0) : st.max_ctx;
            if (s == 0) {
                dp_ctx[at(s, h)] = std::max(dp_ctx[at(s, h)], metric);
            } else if (dp_ctx[at(s - 1, l)] >= 0) {
                dp_ctx[at(s, h)] = std::max(dp_ctx[at(s, h)], std::min(dp_ctx[at(s - 1, l)], metric));
            }
        });
        const int best_ctx = dp_ctx[at(S - 1, L)];

        // Pass 2: among cuts reaching best_ctx on every stage, maximize the minimum VRAM slack across stages.
        const int64_t NEG_INF = std::numeric_limits<int64_t>::min() / 4;
        std::vector<int64_t> dp_slack(size_t(S) * size_t(L + 1), NEG_INF);
        for_each_span([&](int s, int l, int h) {
            const CascadeStagePlan st = make_stage(s, l, h);
            const int metric = (opts.want_ctx > 0 && any_free) ? (st.fits ? 1 : 0) : st.max_ctx;
            if (metric < best_ctx)
                return;
            const int64_t sl = stage_slack(st);
            if (s == 0) {
                dp_slack[at(s, h)] = std::max(dp_slack[at(s, h)], sl);
            } else if (dp_slack[at(s - 1, l)] > NEG_INF) {
                dp_slack[at(s, h)] = std::max(dp_slack[at(s, h)], std::min(dp_slack[at(s - 1, l)], sl));
            }
        });
        const int64_t best_slack = dp_slack[at(S - 1, L)];

        // Pass 3: among cuts reaching best_ctx and best_slack on every stage, minimize sum(slack_s^2),
        // which minimizes the variance of VRAM headroom across all stages (balances non-bottleneck stages too!).
        const double INF_D = std::numeric_limits<double>::infinity();
        std::vector<double> dp_var(size_t(S) * size_t(L + 1), INF_D);
        std::vector<int> from(size_t(S) * size_t(L + 1), -1);
        for_each_span([&](int s, int l, int h) {
            const CascadeStagePlan st = make_stage(s, l, h);
            const int metric = (opts.want_ctx > 0 && any_free) ? (st.fits ? 1 : 0) : st.max_ctx;
            if (metric < best_ctx)
                return;
            const int64_t sl = stage_slack(st);
            if (sl < best_slack)
                return;
            const double cost = double(sl) * double(sl);
            if (s == 0) {
                if (cost < dp_var[at(s, h)]) {
                    dp_var[at(s, h)] = cost;
                    from[at(s, h)] = 0;
                }
            } else if (std::isfinite(dp_var[at(s - 1, l)])) {
                const double cand = dp_var[at(s - 1, l)] + cost;
                if (cand < dp_var[at(s, h)]) {
                    dp_var[at(s, h)] = cand;
                    from[at(s, h)] = l;
                }
            }
        });

        out.cuts.resize(S - 1);
        int cur = L;
        for (int s = S - 1; s > 0; --s) {
            cur = from[at(s, cur)];
            if (cur <= 0 || cur >= L)
                throw std::runtime_error("Cascade planner: failed to reconstruct balanced layer cuts");
            out.cuts[s - 1] = cur;
        }
        for (int s = 0; s < S; ++s) {
            const int lo = s ? out.cuts[s - 1] : 0;
            const int hi = s == S - 1 ? L : out.cuts[s];
            out.stages.push_back(make_stage(s, lo, hi));
        }
    }

    out.max_ctx = out.stages[0].max_ctx;
    out.tight_stage = 0;
    out.fits = true;
    for (int s = 0; s < S; ++s) {
        if (out.stages[s].max_ctx < out.max_ctx) {
            out.max_ctx = out.stages[s].max_ctx;
            out.tight_stage = s;
        }
        if (!out.stages[s].fits)
            out.fits = false;
    }
    return out;
}

// Plans a parallel tensor-split (G9_RSPLIT) of Cascade-3 across R in {2, 4, 8} cards.
// Every rank owns all 52 layers sharded across SSM heads, Attention Q/KV heads, MoE 64-aligned hidden widths,
// and (when opts.rs_lm) output.weight vocab rows. When `exact_rank_weights` is non-empty (exact packed GGUF bytes
// computed per rank), uses those directly; otherwise estimates per-rank weights accurately from `layers` + embed + head.
inline CascadeSplitPlan plan_cascade_rsplit(const std::vector<int> &devs, const std::vector<CascadeLayerCost> &layers,
                                            uint64_t embed_bytes, uint64_t head_bytes,
                                            const std::vector<uint64_t> &card_free,
                                            const std::vector<uint64_t> &card_total, const CascadePlanOpts &opts = {},
                                            const std::vector<uint64_t> &exact_rank_weights = {}) {
    const int L = int(layers.size());
    const int R = int(devs.size());
    if (L != CASCADE_N_LAYER)
        throw std::invalid_argument("Cascade RSPLIT planner: expected 52 layers");
    if (!cascade_rs_valid_ranks(R))
        throw std::invalid_argument("Cascade RSPLIT planner: rank count must be 2, 4, or 8");
    if (!card_free.empty() && int(card_free.size()) != R)
        throw std::invalid_argument("Cascade RSPLIT planner: card_free size mismatch");
    if (!card_total.empty() && int(card_total.size()) != R)
        throw std::invalid_argument("Cascade RSPLIT planner: card_total size mismatch");
    if (!exact_rank_weights.empty() && int(exact_rank_weights.size()) != R)
        throw std::invalid_argument("Cascade RSPLIT planner: exact_rank_weights size mismatch");

    const uint64_t vram_embed_bytes = opts.host_embd ? 0ull : embed_bytes;
    const CascadeSsmSlice ssm0 = cascade_ssm_slice(0, R);
    const CascadeAttnSlice attn0 = cascade_attn_slice(0, R);
    const uint64_t kv_per_tok_rank = uint64_t(CASCADE_N_ATTN) * cascade_kv_per_tok_n(opts.kv_type, attn0.n_kvh_loc);
    const uint64_t kv_win_rank = uint64_t(CASCADE_N_ATTN) * cascade_kv_window_bytes_n(opts.kv_type, attn0.n_kvh_loc);
    const uint64_t state_rank = uint64_t(CASCADE_N_SSM) * uint64_t(ssm0.state_bytes);
    const uint64_t state_bak_rank = (opts.spec_buffers && !opts.host_state_bak) ? state_rank : 0ull;
    // Small replicated vectors per rank: 52x attn_norm (10.75 KiB) + 23x router (1.376 MiB) + output_norm (10.75 KiB).
    constexpr uint64_t REPL_ROUTER_BYTES = uint64_t(CASCADE_N_EMBD) * uint64_t(CASCADE_N_EXPERT) * 4u; // 1,376,256 B
    constexpr uint64_t REPL_NORM_BYTES = uint64_t(CASCADE_N_EMBD) * 4u;                                // 10,752 B

    // Divide a card's free VRAM evenly when G9_ALLOW_DUP_DEVS puts multiple ranks on the same card.
    std::vector<uint64_t> rank_free(R, 0), rank_total(R, 0);
    for (int r = 0; r < R; ++r) {
        const int dup = int(std::count(devs.begin(), devs.end(), devs[r]));
        rank_free[r] = card_free.empty() ? 0 : card_free[r] / uint64_t(std::max(1, dup));
        rank_total[r] = card_total.empty() ? 0 : card_total[r];
    }

    CascadeSplitPlan out;
    out.devs = devs;
    out.rsplit = true;
    out.rs_lm = opts.rs_lm;
    out.host_embd = opts.host_embd;
    out.host_state_bak = opts.host_state_bak;
    out.kv_type = opts.kv_type;
    out.eff_chunk = opts.eff_chunk;

    const int v_loc = CASCADE_N_VOCAB / R;
    for (int r = 0; r < R; ++r) {
        CascadeStagePlan st;
        st.stage = r;
        st.dev = devs[r];
        st.lo = 0;
        st.hi = L;
        st.n_ssm = CASCADE_N_SSM;
        st.n_attn = CASCADE_N_ATTN;
        st.n_moe = CASCADE_N_MOE;
        st.n_kvh_loc = attn0.n_kvh_loc;
        st.has_embed = true;
        st.host_embed = opts.host_embd;
        st.host_state_bak = opts.spec_buffers && opts.host_state_bak;
        st.kv_type = opts.kv_type;
        if (opts.rs_lm) {
            st.has_head = true;
            st.vocab_off = r * v_loc;
            st.vocab_loc = v_loc;
        } else {
            st.has_head = (r == 0);
            st.vocab_off = 0;
            st.vocab_loc = st.has_head ? CASCADE_N_VOCAB : 0;
        }

        if (!exact_rank_weights.empty()) {
            st.weights = exact_rank_weights[r];
        } else {
            uint64_t w = vram_embed_bytes;
            if (opts.rs_lm) {
                const uint64_t head_mat = head_bytes > REPL_NORM_BYTES ? (head_bytes - REPL_NORM_BYTES) : head_bytes;
                w += (head_mat + uint64_t(R) - 1u) / uint64_t(R) + REPL_NORM_BYTES;
            } else if (r == 0) {
                w += head_bytes;
            }
            int moe_idx = 0;
            for (int i = 0; i < L; ++i) {
                const auto &lc = layers[i];
                if (lc.kind == 'S') {
                    const uint64_t sh = lc.weight_bytes > REPL_NORM_BYTES ? (lc.weight_bytes - REPL_NORM_BYTES) : lc.weight_bytes;
                    w += (sh + uint64_t(R) - 1u) / uint64_t(R) + REPL_NORM_BYTES;
                } else if (lc.kind == 'A') {
                    // For R=2, Q/K/V/O all halve; for R=4/8, K/V are 1/2 (1 KV head) while Q/O are 1/R (~1/R + small KV share).
                    const uint64_t sh = lc.weight_bytes > REPL_NORM_BYTES ? (lc.weight_bytes - REPL_NORM_BYTES) : lc.weight_bytes;
                    if (R == 2) {
                        w += (sh + 1u) / 2u + REPL_NORM_BYTES;
                    } else {
                        // Q+O is 32/34 of attn weights (1/R); K+V is 2/34 of attn weights (1/2).
                        const uint64_t qo_part = (sh * 32u) / 34u;
                        const uint64_t kv_part = sh - qo_part;
                        w += (qo_part + uint64_t(R) - 1u) / uint64_t(R) + (kv_part + 1u) / 2u + REPL_NORM_BYTES;
                    }
                } else {
                    const CascadeMoeSlice ms = cascade_moe_slice(moe_idx++, r, R);
                    const uint64_t repl = REPL_NORM_BYTES + REPL_ROUTER_BYTES;
                    const uint64_t sh = lc.weight_bytes > repl ? (lc.weight_bytes - repl) : lc.weight_bytes;
                    // Routed experts are ~98.4% of MoE weights, scaled by exp_rng.len / 1856.
                    w += (sh * uint64_t(ms.exp_rng.len) + uint64_t(CASCADE_EXPERT_FF) - 1u) /
                             uint64_t(CASCADE_EXPERT_FF) +
                         repl;
                }
            }
            st.weights = w;
        }

        st.state_bytes = state_rank;
        st.state_bak_bytes = state_bak_rank;
        st.kv_per_tok = kv_per_tok_rank;
        st.kv_window_bytes = kv_win_rank;
        const uint64_t verify_b =
            (st.has_head && opts.spec_buffers) ? (opts.rs_lm ? CASCADE_VERIFY_LOGITS_BYTES / uint64_t(R)
                                                             : CASCADE_VERIFY_LOGITS_BYTES)
                                               : 0ull;
        st.scratch = opts.scratch_bytes + verify_b + CASCADE_COMM_OVERHEAD_BYTES;
        st.reserve = opts.reserve_bytes;
        st.free_bytes = rank_free[r];
        st.total_bytes = rank_total[r];
        st.max_ctx = cascade_stage_max_ctx(st.free_bytes, st.fixed_bytes(), st.kv_per_tok, opts.ctx_cap);
        if (st.free_bytes == 0) {
            st.fits = true;
        } else if (opts.want_ctx > 0) {
            st.fits = st.need_bytes(opts.want_ctx) <= st.free_bytes;
        } else {
            st.fits = st.max_ctx >= 256;
        }
        out.stages.push_back(st);
    }

    out.max_ctx = out.stages[0].max_ctx;
    out.tight_stage = 0;
    out.fits = true;
    for (int r = 0; r < R; ++r) {
        if (out.stages[r].max_ctx < out.max_ctx) {
            out.max_ctx = out.stages[r].max_ctx;
            out.tight_stage = r;
        }
        if (!out.stages[r].fits)
            out.fits = false;
    }
    return out;
}

// Host-side speculative verification & history rollback state machine (shared between Cascade and unit tests).
struct CascadeCommitAction {
    bool restore_snapshot = false; // true iff n_accept < K (must restore SSM/conv state snapshot)
    int replay_n = 0;              // tokens[0..replay_n-1] to replay from snapshot (0 if full accept or full rollback)
    int logits_row = -1;           // verify_logits row to copy into main logits buffer (-1 if n_accept == 0)
};

struct CascadeSpecState {
    std::vector<int32_t> history;
    std::vector<int32_t> pending;
    int capacity = 0;
    int spec_max = CASCADE_SPEC_MAX;
    int vocab = CASCADE_N_VOCAB;
    bool snapshot_valid = false;
    size_t snapshot_pos = 0;
    uint64_t verify_calls = 0;
    uint64_t rollback_calls = 0;
    uint64_t tokens_verified = 0;
    uint64_t tokens_accepted = 0;

    CascadeSpecState() = default;
    CascadeSpecState(int cap, int smax = CASCADE_SPEC_MAX, int voc = CASCADE_N_VOCAB)
        : capacity(cap), spec_max(smax), vocab(voc) {}

    bool has_pending() const { return !pending.empty(); }
    int pending_width() const { return int(pending.size()); }
    int n_past() const { return int(history.size()); }

    void ensure_idle(const char *what) const {
        if (!pending.empty())
            throw std::logic_error(std::string("Cascade: ") + what + " called before commit_verify");
    }

    void reset() {
        history.clear();
        pending.clear();
        snapshot_valid = false;
        snapshot_pos = 0;
    }

    void push_history(const int32_t *tokens, int n) {
        ensure_idle("push_history");
        history.insert(history.end(), tokens, tokens + n);
    }

    void resume(const int32_t *seq, size_t n) {
        ensure_idle("resume");
        if (n > size_t(capacity))
            throw std::out_of_range("Cascade resume exceeds capacity");
        history.assign(seq, seq + n);
    }

    void begin_verify(const int32_t *tokens, int K) {
        ensure_idle("verify_n");
        if (K < 1 || K > spec_max)
            throw std::invalid_argument("Cascade verify_n width out of range (1.." + std::to_string(spec_max) + ")");
        if (!tokens)
            throw std::invalid_argument("Cascade verify_n null tokens");
        if (history.size() + size_t(K) > size_t(capacity))
            throw std::out_of_range("Cascade verify_n exceeds context capacity");
        for (int i = 0; i < K; ++i) {
            if (tokens[i] < 0 || tokens[i] >= vocab)
                throw std::out_of_range("Cascade verify_n token out of range");
        }
        pending.assign(tokens, tokens + K);
        snapshot_valid = true;
        snapshot_pos = history.size();
        ++verify_calls;
        tokens_verified += uint64_t(K);
    }

    CascadeCommitAction commit_verify(int n_accept) {
        if (pending.empty())
            throw std::logic_error("Cascade: commit_verify without active verify_n");
        const int K = int(pending.size());
        if (n_accept < 0 || n_accept > K)
            throw std::invalid_argument("Cascade commit_verify n_accept out of range (0.." + std::to_string(K) + ")");
        CascadeCommitAction act;
        if (n_accept == K) {
            act.restore_snapshot = false;
            act.replay_n = 0;
            act.logits_row = K - 1;
            history.insert(history.end(), pending.begin(), pending.end());
        } else {
            act.restore_snapshot = true;
            act.replay_n = n_accept;
            act.logits_row = n_accept > 0 ? n_accept - 1 : -1;
            ++rollback_calls;
            // Note: caller replays pending[0..n_accept-1] from restored snapshot (which pushes history if replay_n > 0).
            if (n_accept > 0)
                history.insert(history.end(), pending.begin(), pending.begin() + n_accept);
        }
        tokens_accepted += uint64_t(n_accept);
        pending.clear();
        snapshot_valid = false;
        return act;
    }
};

#ifndef G9_CASCADE_HOST_ONLY

class Cascade {
    struct Engine;
    std::unique_ptr<Engine> engine;
    CascadeSpecState spec_;
    int capacity;
    void forward(const int32_t *, int, bool, bool = false, bool = true);
    std::vector<char> snapshot_state() const;
    friend struct CascadeFixture;

  public:
    static constexpr int chunk = CASCADE_CHUNK;
    static constexpr int spec_max_cols = CASCADE_SPEC_MAX;
    // Includes padded expert tiles, Q8 activations and the dense projection buffers.
    static constexpr size_t scratch_bytes = CASCADE_SCRATCH_BYTES;
    static bool matches(const ModelConfig &m) {
        return m.arch == Arch::NEMOTRON && m.qwen.n_layer == 52 && m.qwen.n_embd == 2688 && m.qwen.n_expert == 128;
    }
    static size_t validate(const GGUFFile &, const ModelConfig &, std::vector<const TensorInfo *> &);
    Cascade(const GGUFFile &, int ctx);
    ~Cascade();
    void reset();
    void rewind(size_t pos);
    void decode(int32_t token);
    bool prefill(const std::vector<int32_t> &tokens, const std::function<bool()> &cancelled = {});
    void logits_to_host(float *);

    // Lossless multi-column speculative verification (K = 1..16).
    // verify_n(tokens, K): snapshots SSM/conv recurrent states, runs K columns bit-identical to sequential decode(),
    //   and computes logits for all K rows [0..K-1].
    // verify_argmax(ids): returns K argmax token IDs matching std::max_element on each row.
    // verify_logits_to_host(row, out): copies row's 131,072 fp32 logits to host.
    // commit_verify(n_accept): commits tokens[0..n_accept-1] (0 <= n_accept <= K). On partial accept (n_accept < K),
    //   restores the SSM/conv snapshot and replays tokens[0..n_accept-1] (skipping lm_head) for 100% bit-exact state.
    int spec_max() const { return spec_max_cols; }
    void verify_n(const int32_t *tokens, int K);
    void verify_argmax(int32_t *ids) const;
    void verify_logits_to_host(int row, float *out) const;
    void commit_verify(int n_accept);

    // For the server (tools/g9-server-solo.inc). read: at most `chunk` tokens, the last one's logits when asked for.
    // The KV rows are append-only and the rest is state_regions(): with those put back as they were after `seq`,
    // resume(seq) goes on from there.
    void read(const int32_t *tokens, int n, bool logits);
    void resume(const int32_t *seq, size_t n) { spec_.resume(seq, n); }
    int n_past() const { return spec_.n_past(); }
    std::vector<StateRegion> state_regions() const;
    hipStream_t stream() const;
    void sync() const;

    int n_stages() const;
    bool is_rsplit() const;
    bool rs_lm_sharded() const;
    std::vector<int> devices() const;
    std::vector<int> cuts() const;
    bool graphs_enabled() const;
    int graph_captures() const;
    int64_t graph_replays() const;
    CascadeKvType kv_type() const;
    bool host_embed() const;
    bool host_state_bak() const;
    int eff_chunk() const;

    // VRAM fit check: accounts for G9_SPLIT or auto-split across multiple GPUs when single card cannot fit.
    static FitPlan fit(const GGUFFile &, const ModelConfig &, bool card = true);
    static FitCards fit_cards(const GGUFFile &, const ModelConfig &, bool card = true);
    int n_vocab() const { return CASCADE_N_VOCAB; }
};

#endif // G9_CASCADE_HOST_ONLY

} // namespace g9
