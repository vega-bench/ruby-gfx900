#include "gemm_common.cuh"
namespace g9 {
#define G9_SKINNY_UNIT_TYPE GGML_TYPE_Q6_K
#define G9_SKINNY_UNIT_FN gemm_skinny_run_q6_k
#include "gemm_skinny.inc"
} // namespace g9
