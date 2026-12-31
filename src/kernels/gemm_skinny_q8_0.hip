#include "gemm_common.cuh"
namespace g9 {
#define G9_SKINNY_UNIT_TYPE GGML_TYPE_Q8_0
#define G9_SKINNY_UNIT_FN gemm_skinny_run_q8_0
#include "gemm_skinny.inc"
} // namespace g9
