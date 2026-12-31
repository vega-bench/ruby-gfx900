// Packed 16-bit K-quant / IQ3 / IQ4 / Q8_0 MoE expert GEMM translation unit (wraps mmqk_pk.inc).
#include "gemm_common.cuh"

namespace g9 {

#include "mmqk_pk.inc"

} // namespace g9
