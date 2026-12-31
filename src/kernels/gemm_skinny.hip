// Fused small-token prefill GEMM dispatcher (per-quant kernels live in gemm_skinny_*.hip for parallel builds).
#include "gemm_common.cuh"

namespace g9 {

#define G9_SKINNY_DISPATCH_ONLY
#include "gemm_skinny.inc"
#undef G9_SKINNY_DISPATCH_ONLY

void gemm_skinny_run_iq3_xxs(const DevMat &, const float *, int64_t, float *, int64_t, int, GemmSkinnyRoute, hipStream_t);
void gemm_skinny_run_iq2_xxs(const DevMat &, const float *, int64_t, float *, int64_t, int, GemmSkinnyRoute, hipStream_t);
void gemm_skinny_run_iq2_xs(const DevMat &, const float *, int64_t, float *, int64_t, int, GemmSkinnyRoute, hipStream_t);
void gemm_skinny_run_iq2_s(const DevMat &, const float *, int64_t, float *, int64_t, int, GemmSkinnyRoute, hipStream_t);
void gemm_skinny_run_iq4_xs(const DevMat &, const float *, int64_t, float *, int64_t, int, GemmSkinnyRoute, hipStream_t);
void gemm_skinny_run_q4_k(const DevMat &, const float *, int64_t, float *, int64_t, int, GemmSkinnyRoute, hipStream_t);
void gemm_skinny_run_q6_k(const DevMat &, const float *, int64_t, float *, int64_t, int, GemmSkinnyRoute, hipStream_t);
void gemm_skinny_run_q8_0(const DevMat &, const float *, int64_t, float *, int64_t, int, GemmSkinnyRoute, hipStream_t);

GemmSkinnyRoute gemm_skinny_route(const V4Layout & L, int64_t ldx, int nt, bool force) {
    switch (skinny_route(L, ldx, nt, force)) {
        case SkinnyRoute::Direct: return GemmSkinnyRoute::Direct;
        case SkinnyRoute::Tile:   return GemmSkinnyRoute::Tile;
        default:                  return GemmSkinnyRoute::None;
    }
}

void gemm_skinny_run(const DevMat & W, const float * x, int64_t ldx, float * out, int64_t ldo, int nt,
                     GemmSkinnyRoute route, hipStream_t st) {
    gemm_units_load();
    switch (W.L.type) {
        case GGML_TYPE_IQ3_XXS: gemm_skinny_run_iq3_xxs(W, x, ldx, out, ldo, nt, route, st); return;
        case GGML_TYPE_IQ2_XXS: gemm_skinny_run_iq2_xxs(W, x, ldx, out, ldo, nt, route, st); return;
        case GGML_TYPE_IQ2_XS:  gemm_skinny_run_iq2_xs(W, x, ldx, out, ldo, nt, route, st); return;
        case GGML_TYPE_IQ2_S:   gemm_skinny_run_iq2_s(W, x, ldx, out, ldo, nt, route, st); return;
        case GGML_TYPE_IQ4_XS:  gemm_skinny_run_iq4_xs(W, x, ldx, out, ldo, nt, route, st); return;
        case GGML_TYPE_Q4_K:    gemm_skinny_run_q4_k(W, x, ldx, out, ldo, nt, route, st); return;
        case GGML_TYPE_Q6_K:    gemm_skinny_run_q6_k(W, x, ldx, out, ldo, nt, route, st); return;
        case GGML_TYPE_Q8_0:    gemm_skinny_run_q8_0(W, x, ldx, out, ldo, nt, route, st); return;
        default: throw std::runtime_error("gemm: unsupported skinny quant type");
    }
}

} // namespace g9
