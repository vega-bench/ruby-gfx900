// Batched prefill matmuls (ruby): weights dequantised to fp16 on the fly (any layout: ROW, R4, v4) and multiplied by
// rocBLAS. ggml's dequantisers define the values (the same numbers ggml's CPU / CUDA paths produce), so the GEMM
// differs from llama.cpp's MMQ only in activation precision (fp16 here, q8_1 there) and summation order.
#pragma once
#include <functional>
#include <hip/hip_runtime.h>
#include "mv.h"
#include "device.h"
#include <vector>

namespace g9 {

bool dq_supported(ggml_type t);
bool dq8_supported(ggml_type t);
// int8 weights of matrix 0 of W (ruby): wq [N][K], ws [N][K/32 * sp] (scale a 32 or, sp 2, a 16 weights), wm [N][K/16]
// (the additive constants of the affine types; untouched for the others)
void dq8(const DevMat & W, int8_t * wq, float * ws, float * wm, int sp, hipStream_t st, int8_t * wsi = nullptr, float * wsd = nullptr);
bool dq8_v3(const V4Layout & L);   // superblock types: the V3 per-16 GEMM (int8 sub-scales x a D a superblock)
// matrix mat of W -> out, fp16. trans = false: [N][K] row-major; trans = true: [K][N] row-major
// ldo (trans only): fp16 values between k rows (0: N), for matrices concatenated along N
void dq_f16(const DevMat & W, int64_t mat, void * out, bool trans, hipStream_t s, int64_t ldo = 0);   // out: fp16
void f32_to_f16(const float * x, void * y, int64_t n, hipStream_t s);
// tiled fp16 matrix transpose: src [rows][cols] -> dst [cols][rows]
void h_trans(const void * src, void * dst, int rows, int cols, hipStream_t s);
// mv_mmq_items for K-quant experts in packed 16-bit arithmetic (mmqk_pk.inc): the same outputs bit for bit. Items of up to
// mmqk_pk_cols(W) rows, a multiple of 8; 0: W is not for them (gfx900 only, G9_MMQK_PK=0: off)
int mmqk_pk_cols(const DevMat & W);
void mmqk_pk_items(const DevMat & W, const int * items, int n, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s);

// a stream on the first n CUs (n <= 0: all). HIP gives a stream with a CU mask a hardware queue of its own; plain streams
// share 4, and a stream behind another one's kernels in the same queue waits for them.
hipStream_t stream_own_queue(int n);

class Gemm {
public:
    explicit Gemm(hipStream_t s, bool own_queue = false);   // own_queue: the dequantising stream on a hardware queue of its own
    ~Gemm();
    // out[nt][N] (fp32, ldo floats between tokens) = x[nt][K] (fp32, ldx) . W^T
    void run(const DevMat & W, const float * x, int64_t ldx, float * out, int64_t ldo, int nt);
    // nw (<= 4) matrices of the same K on the same x: one GEMM over the concatenated weights; out[j] gets W[j]'s
    // [nt][N_j] (ld N_j). All types must be dq_supported.
    void run_multi(const DevMat * const * W, int nw, const float * x, int64_t ldx, float * const * out, int nt);
    // W (the fp16 path's) on fp16 rows: out[nt][N] = x[nt][K] . W^T, both packed (x_trans: x is already [K][nt] for NT)
    void run_h(const DevMat & W, const void * x, void * out, int nt, bool x_trans = false);
    // nw (<= 4) matrices of the same K on packed fp16 rows x[nt][K] (or [K][nt] when x_trans): concatenated packed fp16 out[nt][sum N_j]
    void run_multi_h(const DevMat * const * W, int nw, const void * x, void * out, int nt, bool x_trans = false);
    // true if run_h/run_multi_h for (N, K, nt) will run rocBLAS NT (so callers can pre-transpose x)
    static bool wants_nt_h(int64_t N, int64_t K, int nt);
    // a new chunk: the matmuls will (probably) come in the order of the last chunk; weights of matmul i + 1 are
    // dequantised on a second stream while matmul i runs (G9_GEMM_SYNC=1: off). A different order falls back.
    void begin();
    // x is half of each input row on this card (row split): K / 2 floats a token, cut in pieces of xj_kd. run() quantises its
    // half and xjoin exchanges the int8 form (the 32-blocks are independent: the whole row's numbers). Set for one run().
    std::function<void(const void * src, void * dst, int w, int n)> xjoin;   // n rows of w ints -> this half's places in n rows of 2 w
    int xj_kd = 0;
    static bool int8_path(const DevMat & W);
    // Opt into the fused routes for reads of a few tokens (G9_GEMM_SKINNY, default 1 on gfx900; gemm_skinny.inc).
    // force: any supported shape, for the measuring tool, also where it is not faster.
    void set_skinny(bool on, bool force = false) { skinny_ = on; skinny_force_ = on && force; }
    // Opt into the fused dequant-in-register v_pk_fma_f16 prefill GEMM (G9_GEMM_FUSED, default 0; gemm_f16_fused.inc).
    void set_fused(bool on) { fused_ = on; }
    void set_stream(hipStream_t s);   // the old one must be idle
    // Exact sum of currently allocated transient DevBuf scratch bytes in Gemm (including managed rocBLAS workspace).
    size_t scratch_bytes() const;
    // Peak transient DevBuf scratch bytes observed over the lifetime of this Gemm instance.
    size_t peak_scratch_bytes() const { return peak_scratch_bytes_; }
    // Configured rocBLAS workspace cap in bytes (0 = rocBLAS default).
    size_t workspace_cap_bytes() const { return ws_cap_bytes_; }
    // Syncs active streams (if any scratch is allocated), frees all transient scratch DevBufs, resets schedule/slot
    // state, and returns the bytes freed. Subsequent GEMM/attn calls reallocate lazily with identical results.
    size_t release_scratch();
    // Releases scratch automatically when G9_GEMM_TRANSIENT=1 (or G9_VRAM_TIGHT=1) is enabled.
    void end_prefill();
    bool transient() const { return transient_; }
    bool single_slot() const { return single_slot_; }
    // causal attention of nt query tokens at positions pbase .. pbase + nt - 1 over an f16 KV cache (key row stride
    // n_head_kv * hd halves): ao[nt][n_head][hd] = softmax(scale q k^T) v * sigmoid(gate) (gate null: no gate); q / gate [nt][n_head][hd] fp32
    void attn(const float * q, const void * kc, const void * vc, const float * gate, float * ao, int nt, int pbase,
              int n_head, int n_head_kv, int hd, float scale);
    double dq_ms = 0, mm_ms = 0;   // G9_GEMM_PROF=1: per-phase times (synchronising; turns the overlap off)
private:
    struct Grp {
        const DevMat * w[4] = {};
        int n = 0;
        bool i8 = false, mn = false;   // int8 path; affine member(s)
        bool v3 = false;               // int8 per-16 group on k_mmq3 (G9_GEMM_V3=0: off)
        int sp = 1;                    // int8: scales a 32-block
        bool q8v = false;              // int8: Q8_0 v4 weights read by k_mmq itself (no dequant, no slot)
        bool fused = false;            // fused dequant-in-register v_pk_fma_f16 GEMM (no dequant, no slot)
        size_t bytes() const;          // slot bytes
        int64_t N() const { int64_t s = 0; for (int j = 0; j < n; ++j) s += w[j]->L.N; return s; }
        bool operator==(const Grp & o) const { if (n != o.n || fused != o.fused) return false; for (int j = 0; j < n; ++j) if (w[j] != o.w[j]) return false; return true; }
    };
    void prefetch(int i);
    const void * take(const Grp & g, bool trans, int & slot);   // the next matmul's fp16 weights: prefetched (slot) or dequantised here (-1)
    void run_i8(const Grp & g, const float * x, int64_t ldx, float * const * out, int nt);
    void dq_group(const Grp & g, void * dst, bool trans, hipStream_t s);
    void ensure_workspace();
    void note_scratch();
    void grow_buf(DevBuf & b, size_t bytes, hipStream_t s);
    hipStream_t st_, sdq_ = nullptr;
    void * h_ = nullptr;           // rocblas_handle
    DevBuf ws_buf_;                // capped rocBLAS workspace (G9_GEMM_WORKSPACE_MB / G9_VRAM_TIGHT)
    size_t ws_cap_bytes_ = 0;
    size_t peak_scratch_bytes_ = 0;
    DevBuf xh_, oh_;               // fp16 activation / output scratch
    DevBuf aq_, as_, ap_, ao_;
    DevBuf part_;                  // int8 path: split-K partials [ks][T][N] (k_mmq)
    DevBuf qx_;                    // int8 path: activations (int8, scales, 16-sums)     // attention: q fp16, scores fp32, probabilities fp16, output fp32
    DevBuf qh_;                    // xjoin: this card's half of qx_
    bool skinny_force_ = false;
    unsigned long long skinny_dispatches_ = 0;
    bool skinny_ = false;          // fused float/f16 GEMV/GEMM for small nt, G9_GEMM_SKINNY (default 1 on gfx900)
    bool fused_ = false;           // fused dequant-in-register v_pk_fma_f16 prefill GEMM, G9_GEMM_FUSED (default 0)
    DevBuf slot_[2];               // fp16 weights: prefetched (slot i & 1 for matmul i), or dequantised in place (slot 0)
    Grp slot_mat_[2];
    int slot_pos_[2] = {-1, -1};
    hipEvent_t ev_dq_[2] = {}, ev_mm_[2] = {};
    std::vector<Grp> sched_, cur_;
    int pos_ = 0;
    bool off_ = false, pipe_ = true;
    bool prof_ = false;
    bool transient_ = false;       // G9_GEMM_TRANSIENT=1 (default 0): release scratch at end_prefill()
    bool single_slot_ = false;     // G9_GEMM_1SLOT=1 (default 0): disable slot_[1] double buffering
};

} // namespace g9
