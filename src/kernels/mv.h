// Matrix-vector products on v4-packed weights.
#pragma once
#include <hip/hip_runtime.h>
#include "repack.h"
#include <string>

namespace g9 {

// a weight matrix (or stack of experts) on the device, v4 layout
struct DevMat {
    V4Layout L;
    const uint8_t * d = nullptr;
    const uint8_t * const * exps = nullptr;   // ExpCache: optional device array [L.n_mat] of per-expert base pointers
    bool quant() const;            // activations go in as q8_1 (else fp32)
    const uint8_t * mat(int64_t m) const { return d + (size_t) m * L.mat_bytes; }
};

constexpr int QK8 = 32;            // q8_1 block: half2 (d, d * sum q) + 32 int8
constexpr size_t Q8_BYTES = 36;
inline size_t q8_bytes(int64_t K) { return (size_t) (K / QK8) * Q8_BYTES; }

// L2-bypass nontemporal streaming load for read-only weight matrices (gfx900 4 MiB L2: prevents weights from evicting hot
// activations, KV cache, and GDN recurrent states). Emits slc=1 / glc=1 on AMDGCN with 0 extra instructions or VGPRs.
// Define G9_NO_NT_LOAD to fall back to regular cached loads.
template <typename T>
static __device__ __forceinline__ T g9_nt_load(const T * p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(G9_GFX900) && !defined(G9_NO_NT_LOAD)
    return __builtin_nontemporal_load(p);
#else
    return *p;
#endif
}
#if defined(__HIPCC__) || defined(__clang__)
template <typename T>
static __device__ __forceinline__ T g9_nt_load(const __attribute__((address_space(1))) T * p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(G9_GFX900) && !defined(G9_NO_NT_LOAD)
    return __builtin_nontemporal_load(p);
#else
    return *p;
#endif
}
#endif

// x [nt][K] fp32 -> y [nt][K/32] q8_1 (ggml-cuda's quantize_q8_1 math). K % 32 == 0.
void quantize_q8_1(const float * x, void * y, int64_t K, int nt, hipStream_t s);
// Fused RMSNorm + q8_1 quantization (bit-exact with k_rmsnorm + k_quantize_q8_1). w and y_opt may be null. K % 32 == 0.
void rmsnorm_q8_1(const float * x, const float * w, float eps, float * y_opt, void * q8_out, int64_t K, int nt, hipStream_t st);
// Fused SiLU(gate) * up + q8_1 quantization (bit-exact with silu*mul + k_quantize_q8_1). K % 32 == 0.
void silu_mul_q8_1(const float * gate, const float * up, void * q8_out, int64_t K, int nt, hipStream_t st);

// out[t][n] = sum_k W[n][k] * x[t][k] for t < nt; mat = expert index.
//   quant types: y = q8_1 of x (y_stride = blocks per token); float types: x fp32 (x_stride = floats per token)
// out_stride: floats between tokens' outputs.
// ks > 1: split K over ks blocks per row group; out gets ks partial results, ps floats apart (sum them in fixed order)
void mv_q8(const DevMat & W, int64_t mat, const void * y, int64_t y_stride_blocks, float * out, int64_t out_stride, int nt, hipStream_t s,
           int ks = 1, int64_t ps = 0);
void mv_f32(const DevMat & W, int64_t mat, const float * x, int64_t x_stride, float * out, int64_t out_stride, int nt, hipStream_t s);

// MoE decode: out + z * oz = W[ids[z]] . (y + z * yz q8_1 blocks) for z < nz, one launch; ids on the device (no host
// sync). v4 quant layouts only: false (nothing run) for ROW or float matrices.
bool mv_q8_gate8(const DevMat & W, const int * ids, int rows, const void * y, float * out, hipStream_t s);
bool mv_q8_ids(const DevMat & W, const int * ids, int nz, const void * y, int64_t yz, float * out, int64_t oz, hipStream_t s);
// mv_q8_ids of two matrices of one type and layout (MoE gate and up) in one launch, each with mv_q8_ids's arithmetic:
// oa + z oz = A[ids[z]] . y_z, ob + z oz = B[ids[z]] . y_z. false (nothing run) otherwise or G9_IDS2=0.
bool mv_q8_ids2(const DevMat & A, const DevMat & B, const int * ids, int nz, const void * y, int64_t yz, float * oa, float * ob, int64_t oz,
                hipStream_t s);
// two one-column matvecs in one launch (blockIdx.z = which): oa = A . ya, ob = B . yb, each with mv_q8's arithmetic.
// v4 layouts with a fast kernel, A and B of one type and layout only: false (nothing run) otherwise. G9_PAIR=0: off.
bool mv_q8_pair(const DevMat & A, const void * ya, float * oa, const DevMat & B, const void * yb, float * ob, hipStream_t s);
// four one-column matvecs in one launch (blockIdx.z the matrix): one quant type, K and row-group shape, N may differ.
// false (nothing run) otherwise. The same per-row arithmetic as mv_q8_pair.
// fp32 matvec jobs (same K) for mv_q8_quad to run in its launch: job i owns rows [n0[i], n0[i + 1]) of y[i] = W[i] x[i]
// nt (0 = 1): columns, x K floats and y N_i floats apart
struct F32Jobs { const float * W[4]; const float * x[4]; float * y[4]; int n0[5]; int nj; int K; int nt; };
// nt columns (1..8; y K / 32 blocks and o N floats apart), each column's sums those of nt = 1
bool mv_q8_quad(const DevMat * const W[4], const void * const y[4], float * const o[4], hipStream_t s, const F32Jobs * f = nullptr, int nt = 1);
// MoE prefill: n items (expert e, row r0) on the device (int pairs), one launch: out rows r0 .. r0 + nt - 1 (os floats
// apart) = W[e] . y rows r0 .. (ys q8_1 blocks apart), nt = mv_q8_items_nt(W) columns an item (the same per-column
// arithmetic as mv_q8). v4 quant layouts only: nt 0 / false (nothing run) for ROW or float matrices.
int mv_q8_items_nt(const DevMat & W);
bool mv_q8_items(const DevMat & W, const int * items, int n, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s);
// The same with w = 1, 2 or 4 columns an item, for a few rows that share experts (a draft check): mv_q8_items' arithmetic a column.
// mv_q8_items_w_ok: this matrix has such kernels.
bool mv_q8_items_w_ok(const DevMat & W);
bool mv_q8_items_w(const DevMat & W, const int * items, int n, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s, int w);
// MoE prefill MMQ (mv_mmq.inc): n items (e | rows << 16, r0) on the device (int pairs), one launch: out rows
// r0 .. r0 + rows - 1 (os floats apart) = W[e] . y rows r0 .. (ys q8_1 blocks apart); rows a multiple of 8 and <=
// mv_mmq_cols(W). A wave a 64-row group: each superblock's weights loaded and decoded once an item, the activations
// through scalar loads. NVFP4 / Q8_0 v4 layouts of whole superblocks only: 0 / false (nothing run) otherwise.
// G9_MMQ_NC = 8 | 16 (default) | 32 | 64: the columns (rows of y) an item.
int mv_mmq_cols(const DevMat & W);
// K-quant experts (Q4_K / Q5_K / Q6_K) on the MMQ items too (off by default; the Qwen MoE models turn it on). G9_MMQ_K=0: off.
void mv_set_mmq_k(bool on);
bool mv_mmq_items(const DevMat & W, const int * items, int n, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s);

// The layout a matrix is uploaded in: ROW (the fork's kernel, mv_row.inc) or v4. G9_LAYOUT=v4|row overrides; the
// default per type and shape comes from g9-mvtest side-by-side numbers (the faster one).
V4Layout pick_layout(ggml_type t, int64_t K, int64_t N, int64_t n_mat);
bool row_possible(ggml_type t, int64_t K, int64_t n_mat);   // the fork kernel takes this matrix
int row_kernel_type(const V4Layout & L);   // a ROW matrix's kernel type (R4: ruby pseudo types), else L.type

// out[n] = (up . x)[n] * silu((gate . x)[n]), one token, the fork's fused kernel. false (nothing run) unless both are ROW
// and of one type and shape. G9_NO_GLU=1 turns it off.
bool mv_q8_glu(const DevMat & up, const DevMat & gate, const void * y, float * out, hipStream_t s);

bool mv_q8_glu_ok(const DevMat & up, const DevMat & gate);   // mv_q8_glu would run (not just false) for this pair
// multi-column use (MTP verify, chunked prefill): ROW layout wherever a ROW kernel exists and 4 rows a block for 2..4
// columns (UD-IQ3_XXS MTP depth 1: 36.4 -> 44.6 tok/s). Call before loading weights. G9_MULTI=0 / G9_LAYOUT / G9_ROW_RNC override.
void mv_set_multi(bool on);
int mv_splits(const DevMat & W);   // a good ks for mv_q8 (1 unless the matrix has few row groups)

// Tune table (ruby): launch choices per ggml type, or per matrix shape (TYPE/NxK), overriding the built-in rules.
// Read at load from a per-model file (Qwen35: G9_TUNE, else tune/<model file stem>.tune); g9-lab sets entries live.
//   mv_s    waves a block of the matvecs and items (1..8)      ids_s   waves a block of the MoE decode matvecs
//   ks      split-K of the one-column matvecs (mv_splits)       mmq_on  0: no MMQ items for this type (the matvec items)
//   mmq_nc  columns an MMQ item (8 / 16 / 32 / 64)
enum TuneKey { TUNE_MV_S, TUNE_IDS_S, TUNE_KS, TUNE_MMQ_ON, TUNE_MMQ_NC, TUNE_MMQ_K, TUNE_GKS, TUNE_NKEYS };   // mmq_k: K-quant MMQ kernel, 0 k_mmqk_items, 1 k_mmq_kq (llama.cpp tiles); gks: dense k_mmq split-K
int tune_get(TuneKey k, ggml_type t, int64_t N = 0, int64_t K = 0);   // -1: unset
bool tune_set(const std::string & key, const std::string & type, int v, std::string * err = nullptr);   // v < 0: unset
int tune_load(const std::string & path);   // entries read ("key type value" lines), -1: no file
std::string tune_dump();
void tune_record(bool on);   // on: clear, then count the lookups by (key, type, N, K)
std::string tune_seen();     // "key type/NxK count" lines
void mv_set_wide(bool on);   // 5 to 8 columns in one launch (mv_wide.inc; G9_MV_WIDE), for A/B
void mv_force_generic(bool on);   // A/B: the vecdotq baseline for every type (also G9_GENERIC=1)

} // namespace g9
