// Included by gemm_skinny.hip (dispatch) and gemm_skinny_*.hip (one quant type per TU for parallel builds).
#ifndef G9_SKINNY_DISPATCH_ONLY
struct V4Bytes {
    const uint8_t * mat;
    const DqP & p;
    int64_t row, byte;
    __device__ __forceinline__ V4Bytes operator+(int offset) const {
        return {mat, p, row, byte + offset};
    }
    __device__ __forceinline__ uint8_t operator[](int offset) const {
        const int64_t at = byte + offset;
        return (uint8_t) (v4_word(mat, p, row, at) >> (8 * (at & 3)));
    }
};

// Consume each decoded value in place instead of materializing a
// lane-local float array. The same weight feeds all active columns.
template <int Width>
struct DotValues {
    float (&sums)[Width];
    const float * x;
    int64_t ldx;
    int nt;

    struct Element {
        DotValues & dot;
        int k;
        __device__ __forceinline__ void operator=(float w) const {
#pragma unroll
            for (int c = 0; c < Width; ++c) {
                if (c < dot.nt) dot.sums[c] = fmaf(w, dot.x[c * dot.ldx + k], dot.sums[c]);
            }
        }
    };

    __device__ __forceinline__ Element operator[](int k) { return {*this, k}; }
};

// ROW uses one wave per weight row. V4 interleaves rows, so a
// wave covers 16 rows, each with four lanes advancing through K.
// A lane decodes 32 weights at a time and uses them for every column.
template <ggml_type T, int Width, bool V4>
__global__ void __launch_bounds__(256) k_skinny(const uint8_t * __restrict__ mat, DqP p,
                         const float * __restrict__ x, int64_t ldx,
                         float * __restrict__ out, int64_t ldo, int nt) {
    constexpr int rows_per_wave = V4 ? 16 : 1;
    constexpr int lanes_per_row = 64 / rows_per_wave;
    const int lane = (threadIdx.x % 64) / rows_per_wave;
    const int64_t row = ((int64_t) blockIdx.x * 4 + threadIdx.x / 64) * rows_per_wave +
                        threadIdx.x % rows_per_wave;
    if (row >= p.N) return;

    float sums[Width] = {};
    for (int64_t s = lane; s < p.K / 32; s += lanes_per_row) {
        DotValues<Width> w{sums, x + s * 32, ldx, nt};
        if constexpr (V4) {
            constexpr int qk = DQ<T>::qk;
            DQ<T>::run(V4Bytes{mat, p, row, (s * 32 / qk) * DQ<T>::bs}, (s * 32 % qk) / 32, w);
        } else {
            const auto * bytes = mat + row * p.row_bytes;
            constexpr int qk = DQ<T>::qk;
            DQ<T>::run(bytes + (s * 32 / qk) * DQ<T>::bs, (s * 32 % qk) / 32, w);
        }
    }
#pragma unroll
    for (int c = 0; c < Width; ++c) {
        if (c < nt) {
#pragma unroll
            for (int step = 32; step >= rows_per_wave; step /= 2) sums[c] += __shfl_down(sums[c], step, 64);
            if (lane == 0) out[c * ldo + row] = sums[c];
        }
    }
}

// R4 and IQ4_XS pack 32 values in 16 bytes. Adjacent K values go to
// adjacent lanes so both the activation reads and nibble loads coalesce.
template <ggml_type T, int Width, bool IQ4 = false>
__global__ void __launch_bounds__(256) k_skinny_r4(const uint8_t * __restrict__ mat, DqP p,
                                                    const float * __restrict__ x, int64_t ldx,
                                                    float * __restrict__ out, int64_t ldo, int nt) {
    const int lane = threadIdx.x % 64;
    const int64_t row = (int64_t) blockIdx.x * 4 + threadIdx.x / 64;
    if (row >= p.N) return;

    const bool half_scales = p.r4 >= 4;
    const int block_bytes = !IQ4 && half_scales ? 144 : 136;
    const auto * bytes = mat + row * p.row_bytes;
    const int nibble = (lane / 16 & 1) * 4;
    float sums[Width] = {};
    for (int64_t b = 0; b < p.K / 256; ++b) {
        const auto * data = bytes + b * block_bytes;
        const float d = ldh(data);
        DotValues<Width> w{sums, x + b * 256, ldx, nt};
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            const int sub = 2 * part + lane / 32;
            const int code = (data[(half_scales ? 16 : 8) + sub * 16 + lane % 16] >> nibble) & 15;
            if constexpr (IQ4) {
                const int low = (data[4 + sub / 2] >> (4 * (sub & 1))) & 15;
                const int high = (ld16(data + 2) >> (2 * sub)) & 3;
                w[part * 64 + lane] = d * ((high * 16 + low) - 32) * kvalues_iq4nl[code];
            } else {
                const int scale = half_scales ? data[4 + sub] >> nibble : data[4 + sub / 2] >> (4 * (sub & 1));
                w[part * 64 + lane] = r4_value(p.r4, d, scale & 15, code);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < Width; ++c) {
        if (c < nt) {
#pragma unroll
            for (int step = 32; step > 0; step /= 2) sums[c] += __shfl_down(sums[c], step, 64);
            if (lane == 0) out[c * ldo + row] = sums[c];
        }
    }
}

// The tile stages activations once across four waves. It also stages packed
// weights as aligned dwords, so V4Bytes is only needed for the ragged-K path.
template <ggml_type T, int Width, bool V4>
__global__ void __launch_bounds__(256) k_skinny_tile(const uint8_t * __restrict__ mat, DqP p,
                                                     const float * __restrict__ x, int64_t ldx,
                                                     float * __restrict__ out, int64_t ldo, int nt) {
    constexpr int block_elements = DQ<T>::qk;
    constexpr int block_bytes = DQ<T>::bs;
    constexpr int bytes_per_tile = (256 / block_elements) * block_bytes;
    constexpr bool iq = T == GGML_TYPE_IQ3_XXS || T == GGML_TYPE_IQ2_XXS ||
                        T == GGML_TYPE_IQ2_XS || T == GGML_TYPE_IQ2_S;
    constexpr int max_bytes = iq && bytes_per_tile < 144 ? 144 : bytes_per_tile;
    // An odd LDS row stride avoids the worst same-offset bank aliasing
    // when one half-wave decodes the same field across consecutive rows.
    constexpr int max_words = ((max_bytes + 5) / 4) | 1;
    constexpr int x_stride = 260;
    constexpr int rows = 64;
    __shared__ uint32_t raw[max_words * rows];
    __shared__ float activations[Width * x_stride];

    const int t = threadIdx.x;
    const int r = (t / 64) * 16 + t % 16;
    const int lane = (t % 64) / 16;
    const int64_t row0 = (int64_t) blockIdx.x * rows;
    const int64_t row = row0 + r;
    const int row_tile_bytes = iq && p.r4 ? (p.r4 >= 4 ? 144 : 136) : bytes_per_tile;
    float sums[Width] = {};

    for (int64_t k = 0; k < p.K; k += 256) {
        const int64_t byte = (k / 256) * row_tile_bytes;
        const int skip = V4 ? byte % 4 : 0;
        if constexpr (V4) {
            const int words = (skip + bytes_per_tile + 3) / 4;
            const int64_t first = byte - skip;
            for (int i = t; i < words * rows; i += 256) {
                const int n = i % rows, word = i / rows;
                if (row0 + n < p.N) raw[n * max_words + word] = v4_word(mat, p, row0 + n, first + word * 4);
            }
        } else {
            if ((row_tile_bytes % 4 == 0) && (p.row_bytes % 4 == 0)) {
                const int words = row_tile_bytes / 4;
                for (int i = t; i < words * rows; i += 256) {
                    const int n = i / words, word = i % words;
                    if (row0 + n < p.N) {
                        const auto * src = reinterpret_cast<const uint32_t *>(mat + (row0 + n) * p.row_bytes + byte);
                        raw[n * max_words + word] = src[word];
                    }
                }
            } else {
                // GGUF rows and tile starts are half-word aligned even when
                // quant block sizes are two bytes short of a dword boundary.
                const int halves = row_tile_bytes / 2;
                auto * shared = reinterpret_cast<uint16_t *>(raw);
                for (int i = t; i < halves * rows; i += 256) {
                    const int n = i / halves, h = i % halves;
                    if (row0 + n < p.N) {
                        const auto * src = reinterpret_cast<const uint16_t *>(mat + (row0 + n) * p.row_bytes + byte);
                        shared[n * max_words * 2 + h] = src[h];
                    }
                }
            }
        }
#pragma unroll
        for (int c = 0; c < Width; ++c) {
            if (c < nt) activations[c * x_stride + t] = x[c * ldx + k + t];
        }
        __syncthreads();
        if (row < p.N) {
            const auto * bytes = reinterpret_cast<const uint8_t *>(raw + r * max_words) + skip;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int sub = lane + half * 4;
                DotValues<Width> values{sums, activations + sub * 32, x_stride, nt};
                if constexpr (!V4 && iq) {
                    if (p.r4) dq_r4(bytes, p.r4, sub, values);
                    else DQ<T>::run(bytes, sub, values);
                } else {
                    DQ<T>::run(bytes + (sub * 32 / block_elements) * block_bytes,
                               (sub * 32 % block_elements) / 32, values);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int c = 0; c < Width; ++c) {
        if (c < nt) {
            sums[c] += __shfl_down(sums[c], 32, 64);
            sums[c] += __shfl_down(sums[c], 16, 64);
            if (lane == 0 && row < p.N) out[c * ldo + row] = sums[c];
        }
    }
}

#ifdef G9_GFX900
namespace skinny_f16 {

#define SK_GAS __attribute__((address_space(1)))
typedef float sk_f4 __attribute__((ext_vector_type(4), aligned(4)));
typedef uint32_t sk_u4 __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ float h16_f(uint32_t h) {
    __half_raw r;
    r.x = (uint16_t) h;
    return __half2float(__half(r));
}

static __device__ __forceinline__ uint32_t h2_bcast(float f) {
    return __builtin_bit_cast(uint32_t, __float2half2_rn(f));
}

static __device__ __forceinline__ uint32_t align2(uint32_t hi, uint32_t lo) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_amdgcn_alignbyte(hi, lo, 2);
#else
    return (lo >> 16) | (hi << 16);
#endif
}

static __device__ __forceinline__ uint32_t pk_wt(uint32_t v, uint32_t bias, uint32_t sc, uint32_t add) {
#ifdef __HIP_DEVICE_COMPILE__
    asm("v_pk_add_f16 %0, %0, %1\n\tv_pk_fma_f16 %0, %0, %2, %3"
        : "+&v"(v) : "s"(bias), "v"(sc), "v"(add));
#else
    (void) bias; (void) sc; (void) add;
#endif
    return v;
}

static __device__ __forceinline__ uint32_t pk_wt0(uint32_t v, uint32_t bias, uint32_t sc) {
#ifdef __HIP_DEVICE_COMPILE__
    asm("v_pk_add_f16 %0, %0, %1\n\tv_pk_mul_f16 %0, %0, %2"
        : "+&v"(v) : "s"(bias), "v"(sc));
#else
    (void) bias; (void) sc;
#endif
    return v;
}

static __device__ __forceinline__ void pk_dot8(const uint32_t * w, uint4 x0, uint4 x1, uint32_t & acc) {
#ifdef __HIP_DEVICE_COMPILE__
    asm("v_pk_fma_f16 %0, %1, %9, %0\n\t"
        "v_pk_fma_f16 %0, %2, %10, %0\n\t"
        "v_pk_fma_f16 %0, %3, %11, %0\n\t"
        "v_pk_fma_f16 %0, %4, %12, %0\n\t"
        "v_pk_fma_f16 %0, %5, %13, %0\n\t"
        "v_pk_fma_f16 %0, %6, %14, %0\n\t"
        "v_pk_fma_f16 %0, %7, %15, %0\n\t"
        "v_pk_fma_f16 %0, %8, %16, %0"
        : "+&v"(acc)
        : "v"(w[0]), "v"(w[1]), "v"(w[2]), "v"(w[3]), "v"(w[4]), "v"(w[5]), "v"(w[6]), "v"(w[7]),
          "v"(x0.x), "v"(x0.y), "v"(x0.z), "v"(x0.w), "v"(x1.x), "v"(x1.y), "v"(x1.z), "v"(x1.w));
#else
    (void) w; (void) x0; (void) x1; (void) acc;
#endif
}

template <ggml_type T>
static __device__ __forceinline__ void decode_sub32(const uint32_t * wp, int sub, int q6_off, uint32_t (&w)[16]) {
    if constexpr (T == GGML_TYPE_Q4_K) {
        const float d = h16_f(wp[0] & 0xFFFFu), dm = h16_f(wp[0] >> 16);
        const uint32_t s0 = wp[1], s1 = wp[2], s2 = wp[3];
        uint32_t sc, m;
        if (sub < 4) {
            const int sh = 8 * sub;
            sc = (s0 >> sh) & 63u;
            m  = (s1 >> sh) & 63u;
        } else {
            const int sh = 8 * (sub - 4);
            sc = ((s2 >> sh) & 15u) | (((s0 >> (sh + 6)) & 3u) << 4);
            m  = ((s2 >> (sh + 4)) & 15u) | (((s1 >> (sh + 6)) & 3u) << 4);
        }
        const uint32_t ds = h2_bcast(d * (float) sc);
        const uint32_t nm = h2_bcast(-(dm * (float) m));
        const int c = sub >> 1, u = sub & 1;
        const int qbase = 4 + 8 * c;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t v = (wp[qbase + i] >> (4 * u)) & 0x0F0F0F0Fu;
            w[2 * i]     = pk_wt((v & 0x000F000Fu) | 0x64006400u, 0xE400E400u, ds, nm);
            w[2 * i + 1] = pk_wt(((v >> 8) & 0x000F000Fu) | 0x64006400u, 0xE400E400u, ds, nm);
        }
    } else if constexpr (T == GGML_TYPE_Q6_K) {
        const float d = h16_f(q6_off ? (wp[52] >> 16) : (wp[52] & 0xFFFFu));
        const uint16_t sc2 = *(const uint16_t *) ((const uint8_t *) wp + q6_off + 192 + 2 * sub);
        const uint32_t sa = h2_bcast(d * (float) (int) (int8_t) (sc2 & 0xFFu));
        const uint32_t sb = h2_bcast(d * (float) (int) (int8_t) (sc2 >> 8));
        const int n = sub >> 2, k = sub & 3;
        const int ql_w = (64 * n + (k & 1) * 32) >> 2;
        const int qh_w = (128 + 32 * n) >> 2;
        const int ql_sh = (k >= 2) ? 4 : 0;
        const int qh_sh = 2 * k;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t l = q6_off ? align2(wp[ql_w + i + 1], wp[ql_w + i]) : wp[ql_w + i];
            const uint32_t h = q6_off ? align2(wp[qh_w + i + 1], wp[qh_w + i]) : wp[qh_w + i];
            const uint32_t v = ((l >> ql_sh) & 0x0F0F0F0Fu) |
                               ((qh_sh <= 4 ? (h << (4 - qh_sh)) : (h >> (qh_sh - 4))) & 0x30303030u);
            const uint32_t sc_h2 = i < 4 ? sa : sb;
            w[2 * i]     = pk_wt0((v & 0x00FF00FFu) | 0x64006400u, 0xE420E420u, sc_h2);
            w[2 * i + 1] = pk_wt0(((v >> 8) & 0x00FF00FFu) | 0x64006400u, 0xE420E420u, sc_h2);
        }
    } else if constexpr (T == GGML_TYPE_Q8_0) {
        const uint32_t * const cp = wp + (sub >> 1) * 17;
        const int u = sub & 1;
        const uint32_t d16 = u == 0 ? (cp[0] & 0xFFFFu) : (cp[8] >> 16);
        const uint32_t dh2 = d16 | (d16 << 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q4 = (u == 0 ? align2(cp[i + 1], cp[i]) : cp[9 + i]) ^ 0x80808080u;
            w[2 * i]     = pk_wt0((q4 & 0x00FF00FFu) | 0x64006400u, 0xE480E480u, dh2);
            w[2 * i + 1] = pk_wt0(((q4 >> 8) & 0x00FF00FFu) | 0x64006400u, 0xE480E480u, dh2);
        }
    }
}

// gfx900 packed-FP16 tiled skinny kernel for Q4_K, Q6_K, Q8_0 (K % 256 == 0).
// Stages FP16 activations in even/odd (0,2),(1,3) pair order in LDS (halving LDS footprint),
// decodes weights to __half2 registers, runs v_pk_fma_f16 (2 MACs/lane/clk), and flushes
// each 32-weight sub-block to FP32 accumulators for tight numerical parity.
template <ggml_type T, int Width, bool V4>
__global__ void __launch_bounds__(256) k_skinny_tile_f16(const uint8_t * __restrict__ mat, DqP p,
                                                         const float * __restrict__ x, int64_t ldx,
                                                         float * __restrict__ out, int64_t ldo, int nt) {
    constexpr int WSTRIDE = (T == GGML_TYPE_Q4_K) ? 37 : (T == GGML_TYPE_Q6_K) ? 55 : 69;
    constexpr int rows = 64;
    __shared__ uint32_t raw[WSTRIDE * rows];
    __shared__ uint32_t activations[Width][128];

    const int t = threadIdx.x;
    const int wv = t >> 6, ln = t & 63;
    const int r = wv * 16 + (t & 15);
    const int lane = (t & 63) >> 4;
    const int64_t row0 = (int64_t) blockIdx.x * rows;
    const int64_t row = row0 + r;
    float sums[Width] = {};

    const int64_t nsb = p.K / 256;
#pragma clang loop unroll(disable)
    for (int64_t sb = 0; sb < nsb; ++sb) {
        const int64_t k = sb * 256;
        if constexpr (V4) {
            if constexpr (T == GGML_TYPE_Q4_K) {
                const uint8_t * const b = mat + (size_t) blockIdx.x * p.rg_bytes + (size_t) sb * 36 * 256;
#pragma unroll
                for (int q = wv; q < 9; q += 4) {
                    const sk_u4 v = __builtin_nontemporal_load((const SK_GAS sk_u4 *) (b + (size_t) q * 1024) + ln);
                    uint32_t * const dst = raw + ln * WSTRIDE + 4 * q;
                    dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
                }
            } else if constexpr (T == GGML_TYPE_Q6_K) {
                const int64_t v4_sb = sb >> 1;
                const int h = (int) (sb & 1);
                const uint8_t * const b = mat + (size_t) blockIdx.x * p.rg_bytes + (size_t) v4_sb * 105 * 256;
                if (v4_sb < p.nsb_full) {
                    if (h == 0) {
#pragma unroll
                        for (int q = wv; q <= 13; q += 4) {
                            const sk_u4 v = __builtin_nontemporal_load((const SK_GAS sk_u4 *) (b + (size_t) q * 1024) + ln);
                            uint32_t * const dst = raw + ln * WSTRIDE + 4 * q;
                            dst[0] = v.x;
                            if (4 * q + 1 < 53) dst[1] = v.y;
                            if (4 * q + 2 < 53) dst[2] = v.z;
                            if (4 * q + 3 < 53) dst[3] = v.w;
                        }
                    } else {
#pragma unroll
                        for (int q = 13 + wv; q < 26; q += 4) {
                            const sk_u4 v = __builtin_nontemporal_load((const SK_GAS sk_u4 *) (b + (size_t) q * 1024) + ln);
                            uint32_t * const dst = raw + ln * WSTRIDE + 4 * (q - 13);
                            dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
                        }
                        if (wv == 0)
                            raw[ln * WSTRIDE + 52] = __builtin_nontemporal_load((const SK_GAS uint32_t *) (b + (size_t) 26 * 1024) + ln);
                    }
                } else {
#pragma clang loop unroll(disable)
                    for (int w = wv; w < 53; w += 4) {
                        raw[ln * WSTRIDE + w] = __builtin_nontemporal_load((const SK_GAS uint32_t *) (b + (size_t) w * 256) + ln);
                    }
                }
            } else if constexpr (T == GGML_TYPE_Q8_0) {
                const uint8_t * const b = mat + (size_t) blockIdx.x * p.rg_bytes + (size_t) (sb * 4 + wv) * 17 * 256;
                uint32_t * const dst = raw + ln * WSTRIDE + wv * 17;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const sk_u4 v = __builtin_nontemporal_load((const SK_GAS sk_u4 *) (b + (size_t) q * 1024) + ln);
                    dst[4 * q + 0] = v.x; dst[4 * q + 1] = v.y; dst[4 * q + 2] = v.z; dst[4 * q + 3] = v.w;
                }
                dst[16] = __builtin_nontemporal_load((const SK_GAS uint32_t *) (b + 4096) + ln);
            }
        } else {
            if constexpr (T == GGML_TYPE_Q4_K || T == GGML_TYPE_Q8_0) {
                constexpr int BS = (T == GGML_TYPE_Q4_K) ? 144 : 272;
                constexpr int NW = BS / 4;
                for (int i = t; i < rows * NW; i += 256) {
                    const int n = i / NW, word = i % NW;
                    if (row0 + n < p.N) {
                        raw[n * WSTRIDE + word] = __builtin_nontemporal_load(
                            (const SK_GAS uint32_t *) (mat + (row0 + n) * p.row_bytes + (size_t) sb * BS) + word);
                    }
                }
            } else if constexpr (T == GGML_TYPE_Q6_K) {
                uint16_t * const shared = (uint16_t *) raw;
                for (int i = t; i < rows * 105; i += 256) {
                    const int n = i / 105, h = i % 105;
                    if (row0 + n < p.N) {
                        shared[n * WSTRIDE * 2 + h] = __builtin_nontemporal_load(
                            (const SK_GAS uint16_t *) (mat + (row0 + n) * p.row_bytes + (size_t) sb * 210) + h);
                    }
                }
            }
        }

        constexpr int x_iters = (Width + 3) / 4;
#pragma unroll
        for (int u = 0; u < x_iters; ++u) {
            const int c = u * 4 + wv;
            if (c < Width && c < nt) {
                const sk_f4 v = *(const sk_f4 *) (x + (int64_t) c * ldx + k + 4 * ln);
                activations[c][2 * ln]     = __builtin_bit_cast(uint32_t, __floats2half2_rn(v.x, v.z));
                activations[c][2 * ln + 1] = __builtin_bit_cast(uint32_t, __floats2half2_rn(v.y, v.w));
            }
        }
        g9_lsync();

        if (row < p.N) {
            const uint32_t * const wp = raw + r * WSTRIDE;
            const int q6_off = (V4 && T == GGML_TYPE_Q6_K && (sb & 1)) ? 2 : 0;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int sub = lane + half * 4;
                uint32_t w[16];
                decode_sub32<T>(wp, sub, q6_off, w);
#pragma unroll
                for (int c = 0; c < Width; ++c) {
                    if (c < nt) {
                        const uint4 * const xp = (const uint4 *) (activations[c] + sub * 16);
                        uint32_t hacc = 0u;
                        pk_dot8(w, xp[0], xp[1], hacc);
                        pk_dot8(w + 8, xp[2], xp[3], hacc);
                        const float2 f = __half22float2(__builtin_bit_cast(__half2, hacc));
                        sums[c] += f.x + f.y;
                    }
                }
            }
        }
        g9_lsync();
    }

#pragma unroll
    for (int c = 0; c < Width; ++c) {
        if (c < nt) {
            sums[c] += __shfl_down(sums[c], 32, 64);
            sums[c] += __shfl_down(sums[c], 16, 64);
            if (lane == 0 && row < p.N) out[c * ldo + row] = sums[c];
        }
    }
}

static bool enabled() {
    static const bool v = !getenv("G9_GEMM_SKINNY_F16") || strcmp(getenv("G9_GEMM_SKINNY_F16"), "0") != 0;
    return v;
}

template <ggml_type T, bool V4>
static bool supported(const V4Layout & L) {
    if constexpr (T != GGML_TYPE_Q4_K && T != GGML_TYPE_Q6_K && T != GGML_TYPE_Q8_0) return false;
    if (L.K % 256 != 0 || L.r4 || L.r11) return false;
    if constexpr (!V4) return true;
    else if constexpr (T == GGML_TYPE_Q4_K) return L.g == 1 && L.W == 36 && L.rem == 0;
    else if constexpr (T == GGML_TYPE_Q6_K) return L.g == 2 && L.W == 105 && (L.rem == 0 || (L.rem == 1 && L.W_tail == 53));
    else if constexpr (T == GGML_TYPE_Q8_0) return L.g == 2 && L.W == 17 && L.rem == 0;
    else return false;
}

#undef SK_GAS
} // namespace skinny_f16
#endif
#endif // !G9_SKINNY_DISPATCH_ONLY

#define G9_SKINNY_TYPES(C) \
    C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) \
    C(GGML_TYPE_IQ4_XS) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q6_K) C(GGML_TYPE_Q8_0)

enum class SkinnyRoute { None, Direct, Tile };

#ifndef G9_SKINNY_UNIT_TYPE
static bool skinny_supported(const V4Layout & L, int64_t ldx, int nt) {
    if (nt < 1 || nt > 16 || L.N <= 0 || L.K <= 0 || ldx < L.K) return false;
    switch (L.type) {
#define C(T) case T: return L.K % DQ<T>::qk == 0;
        G9_SKINNY_TYPES(C)
#undef C
        default: return false;
    }
}

struct SkinnyRule {
    ggml_type type;
    int layout;   // matches DqP: ROW, v4, R4
    int K, N;
    unsigned tiled, direct;   // bit M - 1
};

static constexpr SkinnyRule skinny_rules[] = {
#include "gemm_skinny_crossover.inc"
};

static SkinnyRoute skinny_route(const V4Layout & L, int64_t ldx, int nt, bool force) {
    if (!skinny_supported(L, ldx, nt)) return SkinnyRoute::None;
    if (force) {
        const char * tile = getenv("G9_GEMM_SKINNY_TILE");
        return L.K % 256 == 0 && (!tile || strcmp(tile, "0")) ? SkinnyRoute::Tile : SkinnyRoute::Direct;
    }
    const int layout = L.row ? (L.r4 ? 2 : 0) : 1;
    const unsigned width = 1u << (nt - 1);
    for (const auto & rule : skinny_rules) {
        if (rule.type != L.type || rule.layout != layout || rule.K != L.K || rule.N != L.N) continue;
        if (rule.tiled & width) return SkinnyRoute::Tile;
        if (rule.direct & width) return SkinnyRoute::Direct;
        break;
    }
    return SkinnyRoute::None;
}
#endif // !G9_SKINNY_UNIT_TYPE

#ifndef G9_SKINNY_DISPATCH_ONLY
template <ggml_type T, bool V4>
static void launch_skinny(const DevMat & W, const float * x, int64_t ldx,
                          float * out, int64_t ldo, int nt, SkinnyRoute route, hipStream_t st) {
    const auto & L = W.L;
    const DqP p{L.N, L.K, L.row_bytes, L.row ? (L.r4 ? 2 : 0) : 1,
                L.r4, L.W, L.nsb_full, L.rg_bytes, L.blck, L.bs, L.N};
    constexpr int rows_per_block = V4 ? 64 : 4;
    const dim3 grid((unsigned) ((L.N + rows_per_block - 1) / rows_per_block));
    const uint8_t * mat = W.mat(0);
    const auto launch = [&](auto width) {
        if (route == SkinnyRoute::Tile) {
            const dim3 tiled_grid((unsigned) ((L.N + 63) / 64));
#ifdef G9_GFX900
            if constexpr (T == GGML_TYPE_Q4_K || T == GGML_TYPE_Q6_K || T == GGML_TYPE_Q8_0) {
                if (skinny_f16::enabled() && skinny_f16::supported<T, V4>(L)) {
                    skinny_f16::k_skinny_tile_f16<T, decltype(width)::value, V4><<<tiled_grid, 256, 0, st>>>(mat, p, x, ldx, out, ldo, nt);
                    return;
                }
            }
#endif
            k_skinny_tile<T, decltype(width)::value, V4><<<tiled_grid, 256, 0, st>>>(mat, p, x, ldx, out, ldo, nt);
            return;
        }
        if constexpr (!V4 && T == GGML_TYPE_IQ4_XS) {
            k_skinny_r4<T, decltype(width)::value, true><<<grid, 256, 0, st>>>(mat, p, x, ldx, out, ldo, nt);
        } else {
            if (L.r4) k_skinny_r4<T, decltype(width)::value><<<grid, 256, 0, st>>>(mat, p, x, ldx, out, ldo, nt);
            else k_skinny<T, decltype(width)::value, V4><<<grid, 256, 0, st>>>(mat, p, x, ldx, out, ldo, nt);
        }
    };
    if (nt == 1) launch(std::integral_constant<int, 1>{});
    else if (nt <= 4) launch(std::integral_constant<int, 4>{});
    else if (nt <= 8) launch(std::integral_constant<int, 8>{});
    else launch(std::integral_constant<int, 16>{});
    G9_CK(hipGetLastError());
}

#ifdef G9_SKINNY_UNIT_TYPE
void G9_SKINNY_UNIT_FN(const DevMat & W, const float * x, int64_t ldx,
                       float * out, int64_t ldo, int nt, GemmSkinnyRoute route, hipStream_t st) {
    const SkinnyRoute r = route == GemmSkinnyRoute::Tile   ? SkinnyRoute::Tile
                        : route == GemmSkinnyRoute::Direct ? SkinnyRoute::Direct
                        : SkinnyRoute::None;
    if (W.L.row) launch_skinny<G9_SKINNY_UNIT_TYPE, false>(W, x, ldx, out, ldo, nt, r, st);
    else launch_skinny<G9_SKINNY_UNIT_TYPE, true>(W, x, ldx, out, ldo, nt, r, st);
}
#else
static void run_skinny(const DevMat & W, const float * x, int64_t ldx,
                       float * out, int64_t ldo, int nt, SkinnyRoute route, hipStream_t st) {
    switch (W.L.type) {
#define C(T) case T: \
    if (W.L.row) launch_skinny<T, false>(W, x, ldx, out, ldo, nt, route, st); \
    else launch_skinny<T, true>(W, x, ldx, out, ldo, nt, route, st); \
    return;
        G9_SKINNY_TYPES(C)
#undef C
        default: throw std::runtime_error("gemm: unsupported skinny quant type");
    }
}
#endif
#endif // !G9_SKINNY_DISPATCH_ONLY

#undef G9_SKINNY_TYPES
