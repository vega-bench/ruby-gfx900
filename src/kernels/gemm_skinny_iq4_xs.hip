#include "gemm_common.cuh"
namespace g9 {
#define G9_SKINNY_UNIT_TYPE GGML_TYPE_IQ4_XS
#define G9_SKINNY_UNIT_FN gemm_skinny_run_iq4_xs
#include "gemm_skinny.inc"
} // namespace g9
