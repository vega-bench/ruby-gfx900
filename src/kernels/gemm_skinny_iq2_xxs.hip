#include "gemm_common.cuh"
namespace g9 {
#define G9_SKINNY_UNIT_TYPE GGML_TYPE_IQ2_XXS
#define G9_SKINNY_UNIT_FN gemm_skinny_run_iq2_xxs
#include "gemm_skinny.inc"
} // namespace g9
