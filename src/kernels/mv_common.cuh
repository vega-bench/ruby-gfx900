// Internals shared by the matvec translation units (mv.hip and the mv_*.hip kernel units). Not a public header: callers
// include mv.h.
//
// The kernels are templates over the quant type, and compiled as one unit they took half an hour on one core. So each
// kernel family lives in an .inc (mv_generic, mv_fast, mv_mmq, mv_row, mv_wide) that ends in launch functions (mvk_*),
// and small units (mv/*.hip) instantiate those explicitly for a few types each (G9_INST_* below). mv.hip holds the dispatch and
// sees the launch functions as declarations only: a type or column count without an instance is a link error, not a
// silent recompile. Instantiate each mvk_* once: two units with one kernel would register it twice.
// Every unit is built with -ffp-contract=off (G9_MV_UNITS in CMakeLists.txt): fast and generic kernels give the same bits.
#pragma once
#include "common.cuh"
#include "vecdotq.cuh"
#include "mv.h"
#include "device.h"
#include "g9_dot.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace g9 {

template <ggml_type T> struct QT;
#define G9_QT(T, BLK, VD, VDR) template <> struct QT<T> { \
    static constexpr int bs = sizeof(BLK); static constexpr int qk = ggml_cuda_type_traits<T>::qk; \
    static constexpr int qi = ggml_cuda_type_traits<T>::qi; static constexpr int vdr = VDR; \
    static __device__ __forceinline__ float vd(const void * x, const block_q8_1 * y, int iqs) { return VD(x, y, 0, iqs); } };
G9_QT(GGML_TYPE_Q4_0,    block_q4_0,    vec_dot_q4_0_q8_1,    VDR_Q4_0_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q4_1,    block_q4_1,    vec_dot_q4_1_q8_1,    VDR_Q4_1_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q5_0,    block_q5_0,    vec_dot_q5_0_q8_1,    VDR_Q5_0_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q5_1,    block_q5_1,    vec_dot_q5_1_q8_1,    VDR_Q5_1_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q8_0,    block_q8_0,    vec_dot_q8_0_q8_1,    VDR_Q8_0_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q1_0,    block_q1_0,    vec_dot_q1_0_q8_1,    VDR_Q1_0_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q2_0,    block_q2_0,    vec_dot_q2_0_q8_1,    VDR_Q2_0_Q8_1_MMVQ)
G9_QT(GGML_TYPE_MXFP4,   block_mxfp4,   vec_dot_mxfp4_q8_1,   VDR_MXFP4_Q8_1_MMVQ)
G9_QT(GGML_TYPE_NVFP4,   block_nvfp4,   vec_dot_nvfp4_q8_1,   VDR_NVFP4_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q2_K,    block_q2_K,    vec_dot_q2_K_q8_1,    VDR_Q2_K_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q3_K,    block_q3_K,    vec_dot_q3_K_q8_1,    VDR_Q3_K_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q4_K,    block_q4_K,    vec_dot_q4_K_q8_1,    VDR_Q4_K_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q5_K,    block_q5_K,    vec_dot_q5_K_q8_1,    VDR_Q5_K_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q6_K,    block_q6_K,    vec_dot_q6_K_q8_1,    VDR_Q6_K_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ2_XXS, block_iq2_xxs, vec_dot_iq2_xxs_q8_1, VDR_IQ2_XXS_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ2_XS,  block_iq2_xs,  vec_dot_iq2_xs_q8_1,  VDR_IQ2_XS_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ2_S,   block_iq2_s,   vec_dot_iq2_s_q8_1,   VDR_IQ2_S_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ3_XXS, block_iq3_xxs, vec_dot_iq3_xxs_q8_1, VDR_IQ3_XXS_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ3_S,   block_iq3_s,   vec_dot_iq3_s_q8_1,   VDR_IQ3_S_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ1_S,   block_iq1_s,   vec_dot_iq1_s_q8_1,   VDR_IQ1_S_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ1_M,   block_iq1_m,   vec_dot_iq1_m_q8_1,   VDR_IQ1_M_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ4_NL,  block_iq4_nl,  vec_dot_iq4_nl_q8_1,  VDR_IQ4_NL_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ4_XS,  block_iq4_xs,  vec_dot_iq4_xs_q8_1,  VDR_IQ4_XS_Q8_1_MMVQ)

static constexpr int g_of(int bs) { return bs % 4 == 0 ? 1 : bs % 2 == 0 ? 2 : 4; }

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
#define GAS __attribute__((address_space(1)))

// load one superblock's W words for this lane (full superblock: quads then dwords)
template <int W>
static __device__ __forceinline__ void load_sb(const uint8_t * sb, int lane, uint32_t (&wv)[W]) {
    constexpr int Q = W / 4, R = W % 4;
#pragma unroll
    for (int q = 0; q < Q; ++q) {
        const u32x4 v = __builtin_nontemporal_load((const GAS u32x4 *) (sb + q * 1024) + lane);
        wv[4 * q + 0] = v.x; wv[4 * q + 1] = v.y; wv[4 * q + 2] = v.z; wv[4 * q + 3] = v.w;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) wv[4 * Q + r] = __builtin_nontemporal_load((const GAS uint32_t *) (sb + Q * 1024 + r * 256) + lane);
}

// ---- code objects
// HIP loads a unit's code object at its first launch on a card. With 51 units that also happened in the middle of decode, where
// queued sums wait for the other card, and the row split hung (g9-gen --check-n, G9_KV_HOST=0: "waited 30 s", every run). As one
// unit, all matvecs loaded at the first call; mv_units_load, first in every launching function, does the same.
void mv_unit_add(const void * kernel);
void mv_units_load();
static __global__ void k_unit() {}
static const bool g_unit_added = (mv_unit_add((const void *) k_unit), true);

// ---- types by kernel family
// Fast<T>::ok (mv_fast.inc, which checks it against this list)
static constexpr bool fast_type(ggml_type t) {
    return t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S || t == GGML_TYPE_IQ2_S || t == GGML_TYPE_IQ2_XXS || t == GGML_TYPE_IQ2_XS ||
           t == GGML_TYPE_IQ4_XS || t == GGML_TYPE_IQ4_NL || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_NVFP4;
}
// ruby R4 rows (repack.h row4_layout): pseudo types inside ggml_type's range (it has 6 bits: 0..63; COUNT = 44)
static constexpr ggml_type G9_R4X = (ggml_type) 60, G9_R4S = (ggml_type) 61, G9_R42 = (ggml_type) 62, G9_R42H = (ggml_type) 63;
// the ROW kernels (mv_row.inc)
template <ggml_type T> struct RowOk { static constexpr bool ok =
    T == GGML_TYPE_Q4_K || T == GGML_TYPE_Q5_K || T == GGML_TYPE_IQ4_XS || T == GGML_TYPE_Q6_K || T == GGML_TYPE_IQ4_NL ||
    T == GGML_TYPE_Q3_K || T == GGML_TYPE_IQ3_S || T == GGML_TYPE_Q1_0 || T == GGML_TYPE_Q2_0 || T == GGML_TYPE_IQ2_S ||
    T == GGML_TYPE_IQ3_XXS || T == GGML_TYPE_IQ2_XXS || T == GGML_TYPE_IQ2_XS || T == GGML_TYPE_Q2_K || T == G9_R4X || T == G9_R4S || T == G9_R42 || T == G9_R42H ||
    T == GGML_TYPE_IQ1_S; };

// ---- host state and choices (mv.hip)
extern bool g_generic;                    // mv_force_generic
int waves_for(const V4Layout & L);        // waves a block of a v4 matvec
int ids_waves(const V4Layout & L);        // and of the MoE decode kernels

// ---- launch functions, one instance each in the kernel units
// mv_generic.inc (any quant type; NT columns)
template <ggml_type T, int NT> void mvk_gen(const DevMat & W, int64_t m, const void * y, int64_t ys, float * out, int64_t os, int ks, int64_t ps, hipStream_t s);
template <ggml_type T, int NT> int mvk_gen_scratch();   // bytes a lane
template <ggml_type T> void mvk_gen_ids(const DevMat & W, const int * ids, int nz, const block_q8_1 * y, int64_t yz, float * out, int64_t oz, hipStream_t s);
template <ggml_type T> void mvk_gen_ids2(const DevMat & A, const DevMat & B, const int * ids, int nz, const block_q8_1 * y, int64_t yz, float * oa, float * ob,
                                         int64_t oz, hipStream_t s);
template <ggml_type T> void mvk_gen_items(const DevMat & W, int nt, const int2 * it, int n, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s);
// mv_fast.inc (fast_type)
template <ggml_type T, int NT> void mvk_fast(const DevMat & W, int64_t m, const void * y, int64_t ys, float * out, int64_t os, int ks, int64_t ps, hipStream_t s);
template <ggml_type T, int NT> void mvk_fast_wide(const DevMat & W, int64_t m, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s, int ks, int64_t ps);
template <ggml_type T> void mvk_fast_ids(const DevMat & W, const int * ids, int nz, const block_q8_1 * y, int64_t yz, float * out, int64_t oz, hipStream_t s);
template <ggml_type T> void mvk_fast_ids2(const DevMat & A, const DevMat & B, const int * ids, int nz, const block_q8_1 * y, int64_t yz, float * oa, float * ob,
                                          int64_t oz, hipStream_t s);
template <ggml_type T> void mvk_fast_gate8(const DevMat & W, const int * ids, int rows, const block_q8_1 * y, float * out, hipStream_t s);
template <ggml_type T> void mvk_fast_pair(const DevMat & A, const void * ya, float * oa, const DevMat & B, const void * yb, float * ob, hipStream_t s);
template <ggml_type T> bool mvk_fast_quad(const DevMat * const W[4], const void * const y[4], float * const o[4], hipStream_t s, const F32Jobs * f, int nt);
template <ggml_type T> void mvk_fast_items(const DevMat & W, const int2 * it, int n, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s);
template <ggml_type T> void mvk_fast_items_w(const DevMat & W, int w, const int2 * it, int n, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s);
// mv_wide.hip: two columns of a v4 Q4_K matrix, the weights decoded once
void mvk_q4kn2(const DevMat & W, int64_t m, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s, int ks, int64_t ps);
// mv_row.inc (RowOk; NC columns): false when the row is too long for the activations in registers
template <ggml_type T, int NC> bool mvk_row(const uint8_t * vx, const block_q8_1 * y, float * dst, int K, int N, size_t rb, int64_t ys, int64_t os, hipStream_t s);
template <ggml_type T> bool mvk_row_glu(const uint8_t * vup, const uint8_t * vgate, const block_q8_1 * y, float * dst, int K, int N, size_t rb, hipStream_t s);
// mv_mmq.inc (NVFP4, Q8_0) and its K-quant kernels (R11: the G9_R11_PACK layout)
template <ggml_type T> void mvk_mmq(const DevMat & W, int nc, const int2 * it, int n, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s);
template <ggml_type T, bool R11 = false> void mvk_mmqk(const DevMat & W, int nc, const int2 * it, int n, const block_q8_1 * y, int64_t ys, float * out, int64_t os,
                                                       hipStream_t s);

} // namespace g9
