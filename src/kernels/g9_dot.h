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

// g9_code_pf (gfx900): the running kernel's next KB KiB of code read as data, one 64-byte line a lane (ln: the lane's line,
// any number). Vega 10 has no instruction prefetch, and an instruction cache miss goes to HBM (the fetch does not leave the
// line in L2): 0.14 us a cold 64-byte line, measured with the instruction cache evicted, against 0.02 us of execution. A
// line that a data load has brought to L2 costs 0.05 us: 32 KB of straight-line code 72 -> 22 us. The kernels here run
// their code once a launch and evict each other, so most of their lines are cold. Returns the word read: hand it to
// g9_code_pf_done where the wave waits for loads anyway (an unused load would be dropped). KB must not pass the kernel's
// end (the last kernel of the code object may be followed by unmapped memory).
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx900__) && !defined(G9_NO_CODE_PF)
#define G9_CODE_PF 1
#else
#define G9_CODE_PF 0
#endif
template <int KB> static __device__ __forceinline__ uint32_t g9_code_pf(unsigned ln) {
#if G9_CODE_PF
    uint64_t pc;
    asm volatile("s_getpc_b64 %0" : "=s"(pc));
    // a global load: with a FLAT one pending (an integer's plain pointer cast) LLVM drains every load at the next wait
    return ((const __attribute__((address_space(1))) uint32_t *) (pc & ~63ull))[(size_t) (ln % (KB * 16u)) * 16];
#else
    (void) ln; return 0u;
#endif
}
static __device__ __forceinline__ void g9_code_pf_done(uint32_t v) {
#if G9_CODE_PF
    asm volatile("" : : "v"(v));
#else
    (void) v;
#endif
}

// g9_lsync (gfx900): __syncthreads() for data the block passes through LDS only; global loads stay in flight across it.
// Vega 10 has no back-off barrier, so LLVM puts s_waitcnt 0 (every outstanding load, the weights too) before each
// s_barrier. That wait is there for memory faults only: a wave may sit at s_barrier with loads outstanding. LDS writes are
// done at lgkmcnt(0). Not for global memory another thread of the block wrote or will read.
static __device__ __forceinline__ void g9_lsync() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx900__) && !defined(G9_NO_LSYNC)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" : : : "memory");
#else
    __syncthreads();
#endif
}
// for (o = 32 .. 1) v += __shfl_xor(v, o, 64), bit for bit, every lane active. __shfl_xor is a ds_bpermute, an LDS round trip
// (70+ clocks) the next step waits for. Only o = 32 needs it: 16 is a ds_swizzle, 8 .. 1 are DPP moves. row_ror 8 is xor 8;
// row_ror 4 differs from xor 4 by bit 3 at most, and after the o = 8 step lanes i and i ^ 8 hold the same value.
template <int CTRL> static __device__ __forceinline__ float g9_dppf(float v) {
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), CTRL, 0xf, 0xf, false));
}
static __device__ __forceinline__ float g9_sum16(float v) {
    v += g9_dppf<0x128>(v);
    v += g9_dppf<0x124>(v);
    v += g9_dppf<0x4E>(v);
    v += g9_dppf<0xB1>(v);
    return v;
}
static __device__ __forceinline__ float g9_max32(float v) {
    v = fmaxf(v, g9_dppf<0xB1>(v));
    v = fmaxf(v, g9_dppf<0x4E>(v));
    v = fmaxf(v, g9_dppf<0x124>(v));
    v = fmaxf(v, g9_dppf<0x128>(v));
    return fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F)));
}
static __device__ __forceinline__ int g9_sum32(int v) {
    v += __builtin_amdgcn_update_dpp(0, v, 0xB1, 0xf, 0xf, false);
    v += __builtin_amdgcn_update_dpp(0, v, 0x4E, 0xf, 0xf, false);
    v += __builtin_amdgcn_update_dpp(0, v, 0x124, 0xf, 0xf, false);
    v += __builtin_amdgcn_update_dpp(0, v, 0x128, 0xf, 0xf, false);
    return v + __builtin_amdgcn_ds_swizzle(v, 0x401F);
}
static __device__ __forceinline__ float g9_sum64(float v) {
    v += __shfl_xor(v, 32, 64);
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F));
    v += g9_dppf<0x128>(v);
    v += g9_dppf<0x124>(v);
    v += g9_dppf<0x4E>(v);
    v += g9_dppf<0xB1>(v);
    return v;
}
// the wave's maximum (order free), every lane active
static __device__ __forceinline__ float g9_max64(float v) {
    v = fmaxf(v, g9_dppf<0xB1>(v));
    v = fmaxf(v, g9_dppf<0x4E>(v));
    v = fmaxf(v, g9_dppf<0x124>(v));
    v = fmaxf(v, g9_dppf<0x128>(v));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F)));
#if defined(__HIP_DEVICE_COMPILE__)
    float a, b;   // the halves' maxima
    asm("v_readlane_b32 %0, %1, 0" : "=s"(a) : "v"(v));
    asm("v_readlane_b32 %0, %1, 32" : "=s"(b) : "v"(v));
    return fmaxf(a, b);
#else
    return v;
#endif
}
// block_sum<256> (qwen35.hip) with g9_lsync: the same sums in the same order
static __device__ __forceinline__ float g9_block_sum256(float v, float * sh) {
    v = g9_sum64(v);
    const int w = threadIdx.x / 64, l = threadIdx.x % 64;
    g9_lsync();
    if (l == 0) sh[w] = v;
    g9_lsync();
    v = 0.0f;
    for (int i = 0; i < 4; ++i) v += sh[i];
    return v;
}

// ---- packed 16-bit dots (VOP3P, gfx9 on): v_pk_mad_u16 is two 8-bit products and their sums an instruction, against 1.5
// instructions a product for the SDWA dot4 above. The weight bytes are split into even / odd pairs of 16-bit lanes once and
// multiplied with any number of columns' pairs; the caller keeps each 16-bit half's true sum within +-32767 (activations are
// -127 .. 127: g9 q8_1 never holds -128), so the sums are exact. LLVM does not fuse mul + add of <2 x i16> itself.
typedef unsigned short g9_us2 __attribute__((ext_vector_type(2)));
typedef short g9_ss2 __attribute__((ext_vector_type(2)));
// w y + c in each half; y in a scalar register (the same for the whole wave)
static __device__ __forceinline__ uint32_t g9_pkmad(uint32_t w, uint32_t y, uint32_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t r;
    asm("v_pk_mad_u16 %0, %1, %2, %3" : "=v"(r) : "v"(w), "s"(y), "v"(c));
    return r;
#else
    return __builtin_bit_cast(uint32_t, (g9_us2) (__builtin_bit_cast(g9_us2, w) * __builtin_bit_cast(g9_us2, y) + __builtin_bit_cast(g9_us2, c)));
#endif
}
// the same with y in a vector register
static __device__ __forceinline__ uint32_t g9_pkmadv(uint32_t w, uint32_t y, uint32_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t r;
    asm("v_pk_mad_u16 %0, %1, %2, %3" : "=v"(r) : "v"(w), "v"(y), "v"(c));
    return r;
#else
    return __builtin_bit_cast(uint32_t, (g9_us2) (__builtin_bit_cast(g9_us2, w) * __builtin_bit_cast(g9_us2, y) + __builtin_bit_cast(g9_us2, c)));
#endif
}
// w y + c with w, y in vector registers and c in a scalar register (e.g. 0x80008000 bias)
static __device__ __forceinline__ uint32_t g9_pkmadvs(uint32_t w, uint32_t y, uint32_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t r;
    asm("v_pk_mad_u16 %0, %1, %2, %3" : "=v"(r) : "v"(w), "v"(y), "s"(c));
    return r;
#else
    return __builtin_bit_cast(uint32_t, (g9_us2) (__builtin_bit_cast(g9_us2, w) * __builtin_bit_cast(g9_us2, y) + __builtin_bit_cast(g9_us2, c)));
#endif
}
static __device__ __forceinline__ uint32_t g9_pkmul(uint32_t w, uint32_t y) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t r;
    asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(r) : "v"(w), "s"(y));
    return r;
#else
    return __builtin_bit_cast(uint32_t, (g9_us2) (__builtin_bit_cast(g9_us2, w) * __builtin_bit_cast(g9_us2, y)));
#endif
}
static __device__ __forceinline__ uint32_t g9_pkmulv(uint32_t w, uint32_t y) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t r;
    asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(r) : "v"(w), "v"(y));
    return r;
#else
    return __builtin_bit_cast(uint32_t, (g9_us2) (__builtin_bit_cast(g9_us2, w) * __builtin_bit_cast(g9_us2, y)));
#endif
}
static __device__ __forceinline__ uint32_t g9_pkadd(uint32_t a, uint32_t b) { return __builtin_bit_cast(uint32_t, (g9_us2) (__builtin_bit_cast(g9_us2, a) + __builtin_bit_cast(g9_us2, b))); }
static __device__ __forceinline__ uint32_t g9_pksub(uint32_t a, uint32_t b) { return __builtin_bit_cast(uint32_t, (g9_us2) (__builtin_bit_cast(g9_us2, a) - __builtin_bit_cast(g9_us2, b))); }
static __device__ __forceinline__ uint32_t g9_pklshr(uint32_t a, int n) { return __builtin_bit_cast(uint32_t, (g9_us2) (__builtin_bit_cast(g9_us2, a) >> (unsigned short) n)); }
// bytes 0, 2 and bytes 1, 3 of w, sign-extended to 16 bits (VALU)
static __device__ __forceinline__ uint32_t g9_sx_even(uint32_t w) { return __builtin_bit_cast(uint32_t, (g9_ss2) (__builtin_bit_cast(g9_ss2, w << 8) >> (short) 8)); }
static __device__ __forceinline__ uint32_t g9_sx_odd(uint32_t w) { return __builtin_bit_cast(uint32_t, (g9_ss2) (__builtin_bit_cast(g9_ss2, w) >> (short) 8)); }
// the same in pure 32-bit integer ops so wave-uniform values stay in SGPRs (SALU, 0 VALU ops / 0 VGPRs):
// (u & 0x00800080) * 0x01FE maps bit 7 -> 0xFF00 and bit 23 -> 0xFF000000 with no cross-half carry.
static __device__ __forceinline__ uint32_t g9_sx_even_s(uint32_t w) {
    const uint32_t u = w & 0x00FF00FFu;
    return u | ((u & 0x00800080u) * 0x01FEu);
}
static __device__ __forceinline__ uint32_t g9_sx_odd_s(uint32_t w) {
    const uint32_t u = (w >> 8) & 0x00FF00FFu;
    return u | ((u & 0x00800080u) * 0x01FEu);
}
// 0x80008000 bias for biased packed-16 sums (keeps both halves in [0, 65535] for g9_sad_u16)
static __device__ __forceinline__ uint32_t g9_pkbias_s() {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t b;
    asm("s_mov_b32 %0, 0x80008000" : "=s"(b));
    return b;
#else
    return 0x80008000u;
#endif
}
static __device__ __forceinline__ uint32_t g9_pkbias_v() {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t b;
    asm("v_mov_b32 %0, 0x80008000" : "=v"(b));
    return b;
#else
    return 0x80008000u;
#endif
}
// c + unsigned low half + unsigned high half of a (1 op: v_sad_u16)
static __device__ __forceinline__ uint32_t g9_sad_u16(uint32_t a, uint32_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sad_u16(a, 0u, c);
#else
    return c + (a & 0xFFFFu) + (a >> 16);
#endif
}
// the two signed halves added
static __device__ __forceinline__ int g9_hadd16(uint32_t a) {
#if defined(__HIP_DEVICE_COMPILE__) && G9_HAS_PERM
    int r;
    asm("v_add_u32_sdwa %0, sext(%1), sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0 src1_sel:WORD_1" : "=v"(r) : "v"(a));
    return r;
#else
    return (int) (int16_t) (a & 0xFFFFu) + (int) (int16_t) (a >> 16);
#endif
}
