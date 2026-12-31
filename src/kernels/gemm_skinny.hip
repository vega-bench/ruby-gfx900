// Fused small-token prefill GEMM translation unit (wraps gemm_skinny.inc).
#include "gemm_common.cuh"

namespace g9 {

#include "gemm_skinny.inc"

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
    const SkinnyRoute r = route == GemmSkinnyRoute::Tile   ? SkinnyRoute::Tile
                        : route == GemmSkinnyRoute::Direct ? SkinnyRoute::Direct
                        : SkinnyRoute::None;
    run_skinny(W, x, ldx, out, ldo, nt, r, st);
}

} // namespace g9
