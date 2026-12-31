#pragma once
// Native gfx900 (Vega 10 / MI25) LDS-LUT packed-FP16 matvecs for IQ3_XXS and IQ2_S.
//
// Preloads pre-converted FP16 (half2) codebook grids and 0x80008000 sign-flip masks into LDS once per block:
//   - IQ3_XXS: 256 x 2 half2 (2 KiB) + 128 x 4 sign masks (2 KiB) = 4 KiB LDS
//   - IQ2_S:  1024 x 4 half2 (16 KiB) + 256 x 4 sign masks (4 KiB) = 20 KiB LDS
// Inner loop uses nontemporal weight loads (g9_nt_load), 4-cycle LDS lookups, 1-op branchless sign flips
// (v_xor_b32), and 2x-rate v_pk_fma_f16 across NT in {1, 2, 4, 8} columns (chunked for nt > 8), 0 VGPR spills.
//
// Opt-in via G9_MV_IQ_LDS=1 (default 0). Supports both v4 and non-R4 ROW layouts.
#include <hip/hip_runtime.h>
#include <cstdint>
#include "mv.h"

namespace g9 {

// True iff G9_MV_IQ_LDS=1 (opt-in, default 0).
bool mv_iq_lds_enabled();

// True if mv_iq3_xxs_lds / mv_iq2_s_lds can execute this matrix and launch shape.
bool mv_iq_lds_ok(const DevMat & W, int nt, int ks = 1);

// IQ3_XXS LDS-LUT packed-FP16 matvec: out[t][n] = sum_k W[mat][n][k] * y[t][k], y is block_q8_1.
// Returns true if dispatched, false to let caller fall back to existing mv_q8 kernels.
bool mv_iq3_xxs_lds(const DevMat & W, int64_t mat, const void * y, int64_t y_stride_blocks,
                    float * out, int64_t out_stride, int nt, hipStream_t s, int ks = 1, int64_t ps = 0);

// IQ2_S LDS-LUT packed-FP16 matvec: out[t][n] = sum_k W[mat][n][k] * y[t][k], y is block_q8_1.
// Returns true if dispatched, false to let caller fall back to existing mv_q8 kernels.
bool mv_iq2_s_lds(const DevMat & W, int64_t mat, const void * y, int64_t y_stride_blocks,
                  float * out, int64_t out_stride, int nt, hipStream_t s, int ks = 1, int64_t ps = 0);

// Free per-stream activation conversion scratch buffer associated with `s`.
void mv_iq_lds_drop(hipStream_t s);

} // namespace g9
