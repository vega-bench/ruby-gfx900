// g9_dot.h - the packed dot products, on gfx906 (native) and gfx900 (Vega 10 / MI25: no v_dot* instructions).
//
// gfx906 has v_dot4_i32_i8 (__builtin_amdgcn_sdot4) and v_dot2_f32_f16 (__builtin_amdgcn_fdot2); gfx900 has neither.
// g9_sdot4 / g9_fdot2 take the builtins' arguments and give the same numbers bit for bit on both:
//  - sdot4 (clamp = false, the only form used): c + the four signed byte products, wrapping mod 2^32 like the hardware.
//    gfx900: each byte sign-extended into a 24-bit multiply (v_mul_i32_i24, exact for 8-bit
//    inputs); LLVM folds the sign extensions into SDWA operands: 4 v_mul_i32_i24_sdwa + v_add3_u32 a dot4.
//    sdot4(0x01010101, b, c) (the byte sums of the activations) is 3 ops: v_xor (bias each byte by 128), v_sad_u8, v_sub.
//  - fdot2 (clamp = false): (c + a.x * b.x) + a.y * b.y in f32. An f16 x f16 product is exact in f32 (11 + 11 bits
//    of mantissa), so the two fmas round exactly like the plain sum in that order. The order and rounding of
//    v_dot2_f32_f16's internal 3-way add are not documented: on gfx906 it may differ from this by 1 f32 ulp
//    (3 call sites, all attention scores).
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || \
    defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__) || defined(__gfx1030__))
#define G9_HAS_DOT 1
#else
#define G9_HAS_DOT 0
#endif
// v_perm_b32 (__builtin_amdgcn_perm): every gfx8 / gfx9 target, gfx900 included
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx900__) || defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__))
#define G9_HAS_PERM 1
#else
#define G9_HAS_PERM 0
#endif

static __device__ __forceinline__ int g9_sdot4(int a, int b, int c, bool clamp) {
#if G9_HAS_DOT
    (void) clamp;   // every call site passes false; the builtin needs a constant
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    (void) clamp;   // every call site passes false
    if (__builtin_constant_p(a) && a == 0x01010101) {
        // b_i ^ 0x80 read unsigned is b_i + 128: v_sad_u8 sums those onto c, then take off 4 x 128 (all mod 2^32)
        return (int) (__builtin_amdgcn_sad_u8((uint32_t) b ^ 0x80808080u, 0u, (uint32_t) c) - 512u);
    }
#if defined(__HIP_DEVICE_COMPILE__) && !defined(G9_SDOT4_C)
    // one asm block: both operands byte-selected by SDWA, so the compiler cannot extract and keep the bytes of a word
    // shared by several dots (the plain-C form below made it hold 4 registers a word: heavy spills in k_ffn / k_q4_gu).
    // Wrapping adds as the hardware does; each product is exact in the 24-bit multiply.
    int t0, t1, t2;
    asm("v_mul_i32_i24_sdwa %0, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0 src1_sel:BYTE_0\n\t"
        "v_mul_i32_i24_sdwa %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1 src1_sel:BYTE_1\n\t"
        "v_mul_i32_i24_sdwa %2, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2 src1_sel:BYTE_2\n\t"
        "v_add3_u32 %0, %0, %1, %2\n\t"
        "v_mul_i32_i24_sdwa %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3 src1_sel:BYTE_3\n\t"
        "v_add3_u32 %0, %0, %1, %5"
        : "=&v"(t0), "=&v"(t1), "=&v"(t2) : "v"(a), "v"(b), "v"(c));
    return t0;
#else
    // wrapping adds (unsigned), as the hardware does; the products fit 24 bits
    uint32_t r = (uint32_t) c;
    r += (uint32_t) __mul24((int) (int8_t) a, (int) (int8_t) b);
    r += (uint32_t) __mul24(__builtin_amdgcn_sbfe(a, 8, 8), __builtin_amdgcn_sbfe(b, 8, 8));
    r += (uint32_t) __mul24(__builtin_amdgcn_sbfe(a, 16, 8), __builtin_amdgcn_sbfe(b, 16, 8));
    r += (uint32_t) __mul24(a >> 24, b >> 24);
    return (int) r;
#endif
#endif
}

// fdot2 for any 2 x half vector type (_Float16 ext vectors, __half2, the engine's own h2 typedefs)
template <class V>
static __device__ __forceinline__ float g9_fdot2(V a, V b, float c, bool clamp) {
#if G9_HAS_DOT
    (void) clamp;
    return __builtin_amdgcn_fdot2(a, b, c, false);
#else
    (void) clamp;
    typedef _Float16 g9_h2v __attribute__((ext_vector_type(2)));
    const g9_h2v x = __builtin_bit_cast(g9_h2v, a), y = __builtin_bit_cast(g9_h2v, b);
    static_assert(sizeof(V) == 4, "g9_fdot2: two halves");
    return __builtin_fmaf((float) x.y, (float) y.y, __builtin_fmaf((float) x.x, (float) y.x, c));
#endif
}
