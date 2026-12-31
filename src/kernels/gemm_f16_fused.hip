// Fused dequant-in-register v_pk_fma_f16 prefill GEMM translation unit (wraps gemm_f16_fused.inc).
#include "gemm_common.cuh"

namespace g9 {

#include "gemm_f16_fused.inc"

bool gemm_f16_fused_supported(const V4Layout & L) {
    return fused_f16::supported_mat(L);
}

void gemm_f16_fused_run(bool fp16_io, const DevMat * const * W, int nw, const void * x, int64_t ldx,
                        void * const * out_ptrs, const int64_t * ldos, int nt, int x_trans, hipStream_t st) {
    gemm_units_load();
    if (fp16_io) fused_f16::run<true>(W, nw, x, ldx, out_ptrs, ldos, nt, x_trans, st);
    else         fused_f16::run<false>(W, nw, x, ldx, out_ptrs, ldos, nt, x_trans, st);
}

} // namespace g9
