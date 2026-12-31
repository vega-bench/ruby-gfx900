// Host CPU MoE expert miss execution tier (G9_CPU_TIER=1).
// Pure C++17 + OpenMP (AVX-512F/BW/VL + AVX2/FMA runtime-dispatched with portable fallback respecting RUBY_PORTABLE).
//
// Supports:
//   - MXFP4 ("MX4" repacked layout from nemochonk.hip): up + clamp_relu_sqr + down, matching GPU pk_vperm parity
//   - Q4_K / Q5_K / Q6_K (v4 and row layouts): gate/up + silu + down, matching GPU q8_1 integer dot parity
//   - Zero-sync on all-hit layers: pinned shared mailbox (req_seq / done_seq) is never touched when n_missed == 0
//   - Multi-column verify window union: each missed expert is read ONCE from host RAM across all columns that picked it
#pragma once
#include "repack.h"
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace g9 {

// ---- MX4 layout constants (identical to src/models/nemochonk/nemochonk.hip) ----
constexpr size_t CPU_MX4_SB_BYTES = 17 * 256;   // 64 lanes x (4 blocks x 16B qs + 4B e8m0) = 4,352 B/sb

inline size_t cpu_mx4_mat_bytes(int K, int N) {
    return (size_t) (N / 64) * (size_t) (K / 128) * CPU_MX4_SB_BYTES;
}

// Repack raw GGUF block_mxfp4 rows [row0 .. row0+N) x [k0 .. k0+K) into NemoChonk's aligned MX4 layout.
void cpu_repack_mxfp4_slice(const uint8_t * raw_mat, int full_K, int row0, int k0, int K, int N, uint8_t * dst);

// ---- CPU q8_1 activation block (bit-exact match to GPU k_quantize_q8_1 in src/kernels/mv.hip) ----
struct CpuBlockQ8_1 {
    uint16_t d_h = 0;       // fp16 scale d = amax / 127
    uint16_t s_h = 0;       // fp16 (d * sum(qs))
    float    d = 0.0f;      // fp16_to_fp32(d_h)
    int32_t  sum = 0;       // exact sum(qs[0..31])
    int8_t   qs[32] = {};
};

// Quantize K fp32 activations (K % 32 == 0) into K/32 CpuBlockQ8_1 blocks (exact GPU k_quantize_q8_1 math).
void cpu_quantize_q8_1(const float * x, CpuBlockQ8_1 * out, int64_t K);

// Bit-exact IEEE-754 fp16 <-> fp32 helpers and MXFP4 e8m0 / clamp_relu_sqr helpers.
uint16_t cpu_fp32_to_fp16(float f);
float    cpu_fp16_to_fp32(uint16_t h);
float    cpu_e8m0_to_f32(uint8_t x);
float    cpu_clamp_relu_sqr(float x, float clamp_c);

// Runtime feature & environment queries.
bool cpu_tier_env_enabled();        // G9_CPU_TIER=1 (default false)
int  cpu_tier_env_threads();        // G9_CPU_TIER_THREADS (0 = auto)
bool cpu_tier_has_avx2();           // runtime CPUID check (safe under RUBY_PORTABLE=ON)
bool cpu_tier_has_avx512();         // runtime CPUID check for AVX-512F/BW/VL (safe under RUBY_PORTABLE=ON)
bool cpu_tier_simd_active();        // (avx512 || avx2) && G9_CPU_NO_SIMD != 1
const char * cpu_tier_simd_name();  // "AVX-512", "AVX2+FMA", or "portable"

// ---- Low-level multi-column matvec & expert FFN kernels (1..8 columns, single weight pass) ----

// MX4 matvec: out_cols[c * out_stride + row] = dot(mat_mx4[row], x_cols[c * K ..]) for c in [0, n_cols).
// `round_x_f16`: if true, rounds x to fp16 first (closer to GPU pk_vperm v_pk_fma_f16).
void cpu_mv_mx4(const uint8_t * mat_mx4, int K, int N,
                const float * x_cols, int n_cols,
                float * out_cols, int out_stride,
                bool round_x_f16 = false, bool force_portable = false);

// Full MXFP4 expert FFN: out[c] += col_weights[c] * (dn_mx4 * clamp_relu_sqr(up_mx4 * x[c], clamp_c)).
// `out_cols` is accumulated into (caller zeroes once before summing experts).
void cpu_eval_mxfp4_expert(const uint8_t * up_mx4, const uint8_t * dn_mx4,
                           int K_in, int N_ff, int K_out, float clamp_c,
                           const float * x_cols, const float * col_weights, int n_cols,
                           float * out_cols, int out_stride,
                           bool round_x_f16 = false, bool force_portable = false);

// K-quant (Q4_K / Q5_K / Q6_K, v4 or row layout) multi-column matvec with pre-quantized q8_1 activations.
void cpu_mv_v4_kquant(const V4Layout & L, const uint8_t * mat_w,
                      const CpuBlockQ8_1 * y_cols, int y_stride_blocks, int n_cols,
                      float * out_cols, int out_stride,
                      bool force_portable = false);

// Full K-quant expert FFN: out[c] += col_weights[c] * (dn_w * (silu(gate_w * x[c]) * (up_w * x[c]))).
void cpu_eval_kquant_expert(const V4Layout & L_gate, const uint8_t * gate_w,
                            const V4Layout & L_up,   const uint8_t * up_w,
                            const V4Layout & L_down, const uint8_t * dn_w,
                            const CpuBlockQ8_1 * y_cols, int y_stride_blocks,
                            const float * col_weights, int n_cols,
                            float * out_cols, int out_stride,
                            bool force_portable = false);

// ---- CpuExpTier: pinned shared mailbox + persistent OpenMP worker pool + multi-column union ----

enum class CpuExpKind {
    MXFP4_RELU2,    // NemoChonk: up + clamp_relu_sqr + down (MX4 layout; mat 0=up, 1=down)
    KQUANT_SILU,    // Qwen/standard MoE: gate + up + silu(gate)*up + down (v4/row Q4_K/Q5_K/Q6_K; mat 0=gate, 1=up, 2=down)
};

struct CpuExpLayerView {
    CpuExpKind kind = CpuExpKind::MXFP4_RELU2;
    int layer_idx = 0;
    int n_experts = 0;
    int n_slices = 1;               // tensor-split shards summed on host (MXFP4: mat_idx = slice * 2 + {0=up, 1=down})
    int k_in = 0;
    int n_ff = 0;
    int k_out = 0;
    float clamp_c = 16.0f;
    V4Layout L_gate{};
    V4Layout L_up{};
    V4Layout L_down{};
    // Returns host pointer for (expert_id, mat_idx) in host RAM / pinned GTT (nullptr if unavailable).
    std::function<const uint8_t * (int expert_id, int mat_idx)> weight_ptr;
};

struct CpuExpMailbox {
    alignas(64) std::atomic<uint64_t> req_seq{0};
    alignas(64) std::atomic<uint64_t> done_seq{0};
    int layer_idx = 0;
    int n_cols = 0;
    int top_k = 0;
    int n_missed = 0;
    float * inputs = nullptr;       // [max_cols * max_k_in]
    int   * expert_ids = nullptr;   // [max_cols * max_top_k] (< 0 = resident hit on GPU, skip)
    float * weights = nullptr;      // [max_cols * max_top_k]
    float * outputs = nullptr;      // [max_cols * max_k_out]
    int max_cols = 0;
    int max_k_in = 0;
    int max_k_out = 0;
    int max_top_k = 0;
};

struct CpuExpTierStats {
    uint64_t requests = 0;
    uint64_t all_hit_skipped = 0;
    uint64_t total_missed_slots = 0;
    uint64_t unique_experts_eval = 0;
    uint64_t slots_saved_by_union = 0;
    uint64_t weight_bytes_read = 0;
    double   compute_ms = 0.0;
    double   effective_gbps() const {
        return compute_ms > 0.0 ? ((double) weight_bytes_read / (1e6 * compute_ms)) : 0.0;
    }
};

class CpuExpTier {
public:
    struct Config {
        int max_cols = 8;
        int max_k_in = 4096;
        int max_k_out = 4096;
        int max_top_k = 16;
        int n_threads = 0;          // 0 = auto (env / OpenMP max threads)
        int spin_us = 200;          // active atomic spin window before futex/CV sleep
        bool round_x_f16 = false;
        bool force_portable = false;
        // Optional pinned memory allocator (e.g. hipHostMallocMapped) for zero-copy GPU mailbox access.
        std::function<void * (size_t bytes)> alloc_fn;
        std::function<void (void * ptr)> free_fn;
    };

    CpuExpTier() = default;
    ~CpuExpTier();
    CpuExpTier(const CpuExpTier &) = delete;
    CpuExpTier & operator=(const CpuExpTier &) = delete;

    void init(const Config & cfg);
    void shutdown();
    bool active() const { return running_; }

    void register_layer(CpuExpLayerView view);

    // Direct access to the pinned shared mailbox (for GPU kernels / zero-copy producers).
    CpuExpMailbox & mailbox() { return mb_; }
    const CpuExpMailbox & mailbox() const { return mb_; }

    // Submit a missed-expert batch to the persistent worker pool.
    // Returns 0 immediately on all-hit layers (zero sync, worker not woken!).
    // Otherwise returns the request sequence number to pass to wait_seq().
    uint64_t submit_async(int layer_idx, int n_cols, int top_k,
                          const float * inputs, const int * expert_ids, const float * weights);

    // Notify worker when the caller (or GPU kernel) already populated mailbox() buffers directly.
    // Returns 0 immediately if n_missed == 0 (zero sync).
    uint64_t notify_mailbox(int layer_idx, int n_cols, int top_k, int n_missed);

    // Wait for a submitted sequence number to finish (immediate no-op when seq == 0).
    void wait_seq(uint64_t seq);

    // Synchronous convenience wrapper: writes accumulated partial outputs to `out_cols` [n_cols * k_out].
    // Returns true if any missed experts were computed, false on all-hit fast path.
    bool run_sync(int layer_idx, int n_cols, int top_k,
                  const float * inputs, const int * expert_ids, const float * weights,
                  float * out_cols);

    CpuExpTierStats stats() const;
    void reset_stats();

private:
    void worker_loop();
    void execute_mailbox_request();

    Config cfg_{};
    CpuExpMailbox mb_{};
    void * mb_arena_ = nullptr;
    size_t mb_arena_bytes_ = 0;
    std::vector<CpuExpLayerView> layers_;
    std::vector<int> layer_map_;
    std::thread worker_;
    std::mutex wake_mu_;
    std::condition_variable wake_cv_;
    std::mutex done_mu_;
    std::condition_variable done_cv_;
    std::atomic<bool> stop_{false};
    bool running_ = false;
    int n_threads_ = 1;
    mutable std::mutex stats_mu_;
    CpuExpTierStats stats_{};

    // Reusable worker scratch buffers (zero steady-state heap allocations per MoE layer).
    std::vector<float> scr_x_f16_;
    std::vector<float> scr_grp_x_;
    std::vector<float> scr_grp_h_;
    std::vector<float> scr_grp_out_;
    std::vector<const uint8_t *> scr_p0_;
    std::vector<const uint8_t *> scr_p1_;
};

} // namespace g9
