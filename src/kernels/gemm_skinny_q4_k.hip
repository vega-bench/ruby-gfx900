#include "gemm_common.cuh"
namespace g9 {
#define G9_SKINNY_UNIT_TYPE GGML_TYPE_Q4_K
#define G9_SKINNY_UNIT_FN gemm_skinny_run_q4_k
#include "gemm_skinny.inc"
} // namespace g9
