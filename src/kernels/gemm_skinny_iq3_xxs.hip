#include "gemm_common.cuh"
namespace g9 {
#define G9_SKINNY_UNIT_TYPE GGML_TYPE_IQ3_XXS
#define G9_SKINNY_UNIT_FN gemm_skinny_run_iq3_xxs
#include "gemm_skinny.inc"
} // namespace g9
