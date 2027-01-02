#include "z_noise.h"
#include <cstddef>
#include <random>

// Compile only the noise TU with -O2 -mavx2 -mfma -ffp-contract=fast
// -DCPU_CAPABILITY_AVX2 -isystem "$TORCH/include". No libtorch linkage.
// Pinned CPU wheel: torch 2.8.0+cpu, a1cb3cc05d46d198467bebbb6e8fba50a325d4e7.
// Check bit equality again when the compiler or reference headers change.
#if !defined(__AVX2__) || !defined(__FMA__) || !defined(CPU_CAPABILITY_AVX2)
#error "Z reference noise requires the pinned AVX2/FMA build"
#endif
#include <ATen/native/cpu/avx_mathfun.h>

namespace g9image {

// Reproduce the contiguous CPU randn(1,16,64,64) used for one 512x512
// Z-Image request. The transformer sees (16,1,64,64) with the same strides
// for the non-singleton dimensions. No state is shared between requests.
std::vector<float> z_initial_noise(uint32_t seed) {
    constexpr std::size_t count=16*64*64;
    std::vector<float> result(count);
    std::mt19937 engine(seed);
    // ATen/core/TransformationHelper.h: low 24 bits for uniform float32.
    for (float &x:result) x=float(engine() & 0xffffffu)*0x1p-24f;

    // ATen/native/cpu/DistributionTemplates.h pairs the two halves of
    // each 16-element block. Use the wheel's log and sin/cos polynomials.
    const auto tau=_mm256_set1_ps(0x1.921fb6p+2f);
    const auto one=_mm256_set1_ps(1.f);
    const auto zero=_mm256_setzero_ps();
    for (std::size_t i=0;i<count;i+=16) {
        float *p=result.data()+i;
        auto uniform=_mm256_sub_ps(one,_mm256_loadu_ps(p));
        auto radius=_mm256_sqrt_ps(_mm256_mul_ps(_mm256_set1_ps(-2.f),log256_ps(uniform)));
        auto angle=_mm256_mul_ps(tau,_mm256_loadu_ps(p+8));
        __m256 sine,cosine;
        sincos256_ps(angle,&sine,&cosine);
        // The final unit-scale transform also canonicalizes negative zero.
        _mm256_storeu_ps(p,_mm256_fmadd_ps(radius,cosine,zero));
        _mm256_storeu_ps(p+8,_mm256_fmadd_ps(radius,sine,zero));
    }
    return result;
}
} // namespace g9image
