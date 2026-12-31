// Fused dequant-in-register v_pk_fma_f16 prefill GEMM for gfx900 (included by gemm.hip).
// Supports Q4_K, Q5_K, Q6_K, Q8_0 in both v4 and ROW layouts (K % 256 == 0), for both:
//   - run_multi   (FP32 in, FP32 SplitOut out, zero k_f2h4 / k_h2f4 / dq_f16 HBM2 round-trips)
//   - run_multi_h (FP16 in, FP16 contiguous out, both x_trans=false and x_trans=true)
//
// Tile geometry: BM=64 output rows x BN=64 tokens x BK=64 K-step, 256 threads (4 waves/block):
//   - Each wave owns the 64 rows (lane = row 0..63, matching v4's 64-row groups) x 16 tokens.
//   - Compressed weights are staged once per block in LDS via nontemporal coalesced loads (<= 14 KB),
//     reused across all 4 waves (64 tokens), and decoded directly to __half2 registers per 32-weight
//     sub-block using the IEEE-754 0x6400 bias trick (v_pk_add_f16 + v_pk_fma_f16 / v_pk_mul_f16).
//   - Activations [2][64][32] (__half2 in even/odd (0,2),(1,3) pair order, 16 KB double-buffered) are
//     prefetched into registers during the previous chunk's 512 v_pk_fma_f16s and synced via g9_lsync().
//   - FP16 partial sums flush to FP32 accumulators every 128 K elements -> zero FP16 overflow for any K
//     (including K > 4096 in a single launch without split-K passes) and tight parity with GEMM_KC=1024.
//   - Total LDS <= 30 KB (2 blocks/CU = 8 waves/CU), ~90 VGPRs -> 0 register spills under __launch_bounds__(256).

namespace fused_f16 {

typedef float f4u __attribute__((ext_vector_type(4), aligned(4)));
typedef uint32_t u2u __attribute__((ext_vector_type(2), aligned(4)));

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

static __device__ __forceinline__ uint2 deinterleave_h4(uint2 v) {
#ifdef __HIP_DEVICE_COMPILE__
    return make_uint2(__builtin_amdgcn_perm(v.y, v.x, 0x05040100u),
                      __builtin_amdgcn_perm(v.y, v.x, 0x07060302u));
#else
    const uint32_t h0 = v.x & 0xFFFFu, h1 = v.x >> 16, h2 = v.y & 0xFFFFu, h3 = v.y >> 16;
    return make_uint2(h0 | (h2 << 16), h1 | (h3 << 16));
#endif
}

// Convert two biased FP16 integers (0x6400 | u) -> (u - bias) * sc + add in packed FP16.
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

// Decode 32 weights of sub-block `sub` (0..7 for K-quants, 0..1 for Q8_0 64-element chunk) into
// w[0..15] as __half2 in even/odd order: w[2*i] = (e_{4i+0}, e_{4i+2}), w[2*i+1] = (e_{4i+1}, e_{4i+3}).
template <ggml_type T>
static __device__ __forceinline__ void decode_sub32(const uint32_t * wp, int sub, int q6_off, uint32_t (&w)[16]) {
    if constexpr (T == GGML_TYPE_Q4_K || T == GGML_TYPE_Q5_K) {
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
        const int qbase = (T == GGML_TYPE_Q5_K ? 12 : 4) + 8 * c;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t v = (wp[qbase + i] >> (4 * u)) & 0x0F0F0F0Fu;
            if constexpr (T == GGML_TYPE_Q5_K) {
                const uint32_t h = wp[4 + i];
                v |= (sub <= 4 ? (h << (4 - sub)) : (h >> (sub - 4))) & 0x10101010u;
            }
            w[2 * i]     = pk_wt((v & 0x00FF00FFu) | 0x64006400u, 0xE400E400u, ds, nm);
            w[2 * i + 1] = pk_wt(((v >> 8) & 0x00FF00FFu) | 0x64006400u, 0xE400E400u, ds, nm);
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
        const uint32_t d16 = sub == 0 ? (wp[0] & 0xFFFFu) : (wp[8] >> 16);
        const uint32_t dh2 = d16 | (d16 << 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q4 = (sub == 0 ? align2(wp[i + 1], wp[i]) : wp[9 + i]) ^ 0x80808080u;
            w[2 * i]     = pk_wt0((q4 & 0x00FF00FFu) | 0x64006400u, 0xE480E480u, dh2);
            w[2 * i + 1] = pk_wt0(((q4 >> 8) & 0x00FF00FFu) | 0x64006400u, 0xE480E480u, dh2);
        }
    }
}

struct FusedGrp {
    const uint8_t * mat[4];
    size_t row_bytes[4];
    size_t rg_bytes[4];
    int64_t c0[5];
    void * out[4];
    int64_t ldo[4];
    int n;
};

template <ggml_type T> struct Traits;
template <> struct Traits<GGML_TYPE_Q4_K> { static constexpr int WSTRIDE = 37; };
template <> struct Traits<GGML_TYPE_Q5_K> { static constexpr int WSTRIDE = 45; };
template <> struct Traits<GGML_TYPE_Q6_K> { static constexpr int WSTRIDE = 55; };
template <> struct Traits<GGML_TYPE_Q8_0> { static constexpr int WSTRIDE = 17; };

// Fused dequant-in-register v_pk_fma_f16 GEMM kernel for Q4_K, Q5_K, Q6_K, Q8_0 (K % 256 == 0).
template <ggml_type T, bool V4, bool FP16_IO>
__global__ void __launch_bounds__(256)
k_gemm_fused_f16(FusedGrp fg, const void * __restrict__ xv, int64_t ldx, int64_t K, int nt, int64_t nsb_full, int x_trans) {
    constexpr int WSTRIDE = Traits<T>::WSTRIDE;
    constexpr bool Q8 = (T == GGML_TYPE_Q8_0);
    __shared__ uint32_t wraw[Q8 ? 2 : 1][64 * WSTRIDE];
    __shared__ uint32_t xs[2][64][32];   // [buf][tok][k_pair in (0,2),(1,3) order]

    const int tid = threadIdx.x;
    const int wv = tid >> 6, lane = tid & 63;
    const int64_t grow0 = (int64_t) blockIdx.x * 64;
    const int t0 = (int) blockIdx.y * 64;
    const int tb = wv * 16;

    // Locate which stacked matrix owns this 64-row tile (uniform across the entire block).
    int mj = 0;
    while (mj + 1 < fg.n && grow0 >= fg.c0[mj + 1]) ++mj;
    const uint8_t * const mat = fg.mat[mj];
    const int64_t row0 = grow0 - fg.c0[mj];
    const int64_t mat_N = fg.c0[mj + 1] - fg.c0[mj];
    const size_t row_bytes = fg.row_bytes[mj];
    const size_t rg_bytes = fg.rg_bytes[mj];

    const float * const xf = (const float *) xv;
    const __half * const xh = (const __half *) xv;
    const int tok0 = tid >> 4, seg = tid & 15;
    const int tr_tok = tid & 63, tr_kg = tid >> 6;

    f4u rxf[4];
    uint2 rxh[4];

    auto load_x = [&](int64_t k_base) {
        if constexpr (!FP16_IO) {
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int tok = u * 16 + tok0;
                if (t0 + tok < nt)
                    rxf[u] = *(const f4u *) (xf + (int64_t) (t0 + tok) * ldx + k_base + seg * 4);
                else
                    rxf[u] = (f4u) {0.0f, 0.0f, 0.0f, 0.0f};
            }
        } else if (!x_trans) {
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int tok = u * 16 + tok0;
                if (t0 + tok < nt) {
                    const u2u v = *(const u2u *) (xh + (int64_t) (t0 + tok) * K + k_base + seg * 4);
                    rxh[u] = make_uint2(v.x, v.y);
                } else {
                    rxh[u] = make_uint2(0u, 0u);
                }
            }
        } else {
            const uint16_t * const x16 = (const uint16_t *) xh;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (t0 + tr_tok < nt) {
                    const int64_t kb = k_base + (u * 4 + tr_kg) * 4;
                    const uint32_t h0 = x16[(kb + 0) * nt + (t0 + tr_tok)];
                    const uint32_t h1 = x16[(kb + 1) * nt + (t0 + tr_tok)];
                    const uint32_t h2 = x16[(kb + 2) * nt + (t0 + tr_tok)];
                    const uint32_t h3 = x16[(kb + 3) * nt + (t0 + tr_tok)];
                    rxh[u] = make_uint2(h0 | (h2 << 16), h1 | (h3 << 16));
                } else {
                    rxh[u] = make_uint2(0u, 0u);
                }
            }
        }
    };

    auto store_x = [&](int buf) {
        if constexpr (!FP16_IO) {
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int tok = u * 16 + tok0;
                const uint32_t he = __builtin_bit_cast(uint32_t, __floats2half2_rn(rxf[u].x, rxf[u].z));
                const uint32_t ho = __builtin_bit_cast(uint32_t, __floats2half2_rn(rxf[u].y, rxf[u].w));
                ((uint2 *) xs[buf][tok])[seg] = make_uint2(he, ho);
            }
        } else if (!x_trans) {
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int tok = u * 16 + tok0;
                ((uint2 *) xs[buf][tok])[seg] = deinterleave_h4(rxh[u]);
            }
        } else {
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                ((uint2 *) xs[buf][tr_tok])[u * 4 + tr_kg] = rxh[u];
            }
        }
    };

    float sum[16] = {};
    uint32_t acc[16] = {};
    const bool wave_active = (t0 + tb < nt);

    auto mma_sub32 = [&](const uint32_t (&w)[16], int buf, int sub_in_chunk) {
        const int xoff = sub_in_chunk * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint4 * const xp = (const uint4 *) (xs[buf][tb + j] + xoff);
            const uint4 x0 = xp[0], x1 = xp[1];
            pk_dot8(w, x0, x1, acc[j]);
            const uint4 x2 = xp[2], x3 = xp[3];
            pk_dot8(w + 8, x2, x3, acc[j]);
        }
    };

    auto flush_acc = [&]() {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float2 f = __half22float2(__builtin_bit_cast(__half2, acc[j]));
            sum[j] += f.x + f.y;
            acc[j] = 0u;
        }
    };

    if constexpr (Q8) {
        // Q8_0: 64 K-elements per chunk (2 blocks = 68 B = 17 dwords), double-buffered in LDS.
        const int64_t nchunks = K / 64;
        g9_u4 rw_q;
        uint32_t rw_t = 0u;
        uint32_t rw_row[5];

        auto load_w8 = [&](int64_t c64) {
            if constexpr (V4) {
                const uint8_t * const b = mat + (size_t) (row0 / 64) * rg_bytes + (size_t) c64 * 17 * 256;
                rw_q = __builtin_nontemporal_load((const G9_GAS g9_u4 *) (b + (size_t) wv * 1024) + lane);
                if (wv == 0) rw_t = __builtin_nontemporal_load((const G9_GAS uint32_t *) (b + 4096) + lane);
            } else {
#pragma unroll
                for (int u = 0; u < 5; ++u) {
                    const int i = tid + 256 * u;
                    if (i < 64 * 17) {
                        const int r = i / 17, col = i % 17;
                        rw_row[u] = (row0 + r < mat_N)
                            ? __builtin_nontemporal_load((const G9_GAS uint32_t *) (mat + (size_t) (row0 + r) * row_bytes + (size_t) c64 * 68) + col)
                            : 0u;
                    }
                }
            }
        };

        auto store_w8 = [&](int buf) {
            if constexpr (V4) {
                uint32_t * const dst = wraw[buf] + lane * 17 + 4 * wv;
                dst[0] = rw_q.x; dst[1] = rw_q.y; dst[2] = rw_q.z; dst[3] = rw_q.w;
                if (wv == 0) wraw[buf][lane * 17 + 16] = rw_t;
            } else {
#pragma unroll
                for (int u = 0; u < 5; ++u) {
                    const int i = tid + 256 * u;
                    if (i < 64 * 17) wraw[buf][i] = rw_row[u];
                }
            }
        };

        load_w8(0);
        load_x(0);
        store_w8(0);
        store_x(0);
        g9_lsync();

#pragma clang loop unroll(disable)
        for (int64_t c64 = 0; c64 < nchunks; ++c64) {
            const int cur = (int) (c64 & 1);
            const int nxt = cur ^ 1;
            const bool has_next = (c64 + 1 < nchunks);
            if (has_next) {
                load_w8(c64 + 1);
                load_x((c64 + 1) * 64);
            }
            if (wave_active) {
                const uint32_t * const wp = wraw[cur] + lane * 17;
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    uint32_t w[16];
                    decode_sub32<GGML_TYPE_Q8_0>(wp, u, 0, w);
                    mma_sub32(w, cur, u);
                }
                if (c64 & 1) flush_acc();
            }
            if (has_next) {
                store_w8(nxt);
                store_x(nxt);
                g9_lsync();
            }
        }
    } else {
        // Q4_K / Q5_K / Q6_K: 256 K-elements per superblock (4 chunks of 64 K-elements).
        const int64_t nsb = K / 256;

        auto load_wsb = [&](int64_t sb) {
            if constexpr (V4) {
                if constexpr (T == GGML_TYPE_Q4_K || T == GGML_TYPE_Q5_K) {
                    constexpr int W = (T == GGML_TYPE_Q5_K) ? 44 : 36;
                    constexpr int Q = W / 4;
                    const uint8_t * const b = mat + (size_t) (row0 / 64) * rg_bytes + (size_t) sb * W * 256;
#pragma unroll
                    for (int q = wv; q < Q; q += 4) {
                        const g9_u4 v = __builtin_nontemporal_load((const G9_GAS g9_u4 *) (b + (size_t) q * 1024) + lane);
                        uint32_t * const dst = wraw[0] + lane * WSTRIDE + 4 * q;
                        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
                    }
                } else if constexpr (T == GGML_TYPE_Q6_K) {
                    const int64_t v4_sb = sb >> 1;
                    const int h = (int) (sb & 1);
                    const uint8_t * const b = mat + (size_t) (row0 / 64) * rg_bytes + (size_t) v4_sb * 105 * 256;
                    if (v4_sb < nsb_full) {
                        if (h == 0) {
#pragma unroll
                            for (int q = wv; q <= 13; q += 4) {
                                const g9_u4 v = __builtin_nontemporal_load((const G9_GAS g9_u4 *) (b + (size_t) q * 1024) + lane);
                                uint32_t * const dst = wraw[0] + lane * WSTRIDE + 4 * q;
                                dst[0] = v.x;
                                if (4 * q + 1 < 53) dst[1] = v.y;
                                if (4 * q + 2 < 53) dst[2] = v.z;
                                if (4 * q + 3 < 53) dst[3] = v.w;
                            }
                        } else {
#pragma unroll
                            for (int q = 13 + wv; q < 26; q += 4) {
                                const g9_u4 v = __builtin_nontemporal_load((const G9_GAS g9_u4 *) (b + (size_t) q * 1024) + lane);
                                uint32_t * const dst = wraw[0] + lane * WSTRIDE + 4 * (q - 13);
                                dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
                            }
                            if (wv == 0)
                                wraw[0][lane * WSTRIDE + 52] = __builtin_nontemporal_load((const G9_GAS uint32_t *) (b + (size_t) 26 * 1024) + lane);
                        }
                    } else {
                        // Odd-K tail superblock (rem == 1, W_tail == 53, h == 0): lane-major dwords.
#pragma clang loop unroll(disable)
                        for (int w = wv; w < 53; w += 4) {
                            wraw[0][lane * WSTRIDE + w] = __builtin_nontemporal_load((const G9_GAS uint32_t *) (b + (size_t) w * 256) + lane);
                        }
                    }
                }
            } else {
                if constexpr (T == GGML_TYPE_Q4_K || T == GGML_TYPE_Q5_K) {
                    constexpr int BS = (T == GGML_TYPE_Q5_K) ? 176 : 144;
                    constexpr int NW = BS / 4;
                    for (int i = tid; i < 64 * NW; i += 256) {
                        const int r = i / NW, col = i % NW;
                        wraw[0][r * WSTRIDE + col] = (row0 + r < mat_N)
                            ? __builtin_nontemporal_load((const G9_GAS uint32_t *) (mat + (size_t) (row0 + r) * row_bytes + (size_t) sb * BS) + col)
                            : 0u;
                    }
                } else if constexpr (T == GGML_TYPE_Q6_K) {
                    uint16_t * const w16 = (uint16_t *) wraw[0];
                    for (int i = tid; i < 64 * 105; i += 256) {
                        const int r = i / 105, col = i % 105;
                        w16[r * (WSTRIDE * 2) + col] = (row0 + r < mat_N)
                            ? __builtin_nontemporal_load((const G9_GAS uint16_t *) (mat + (size_t) (row0 + r) * row_bytes + (size_t) sb * 210) + col)
                            : (uint16_t) 0;
                    }
                }
            }
        };

        load_wsb(0);
        load_x(0);
        store_x(0);
        g9_lsync();

#pragma clang loop unroll(disable)
        for (int64_t sb = 0; sb < nsb; ++sb) {
            const int q6_off = (V4 && T == GGML_TYPE_Q6_K && (sb & 1)) ? 2 : 0;
#pragma clang loop unroll(disable)
            for (int c = 0; c < 4; ++c) {
                const int cur = c & 1;
                const int nxt = cur ^ 1;
                const int64_t next_k = sb * 256 + (c + 1) * 64;
                const bool has_next_x = (next_k < K);
                if (has_next_x) load_x(next_k);
                if (wave_active) {
                    const uint32_t * const wp = wraw[0] + lane * WSTRIDE;
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t w[16];
                        decode_sub32<T>(wp, 2 * c + u, q6_off, w);
                        mma_sub32(w, cur, u);
                    }
                    if (c & 1) flush_acc();
                }
                if (has_next_x) store_x(nxt);
                g9_lsync();
            }
            if (sb + 1 < nsb) {
                load_wsb(sb + 1);
                g9_lsync();
            }
        }
    }

    const int64_t row = row0 + lane;
    if (row < mat_N && wave_active) {
        if constexpr (FP16_IO) {
            __half * const op = (__half *) fg.out[mj] + row;
            const int64_t ldo = fg.ldo[mj];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int t = t0 + tb + j;
                if (t < nt) op[(int64_t) t * ldo] = __float2half(sum[j]);
            }
        } else {
            float * const op = (float *) fg.out[mj] + row;
            const int64_t ldo = fg.ldo[mj];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int t = t0 + tb + j;
                if (t < nt) op[(int64_t) t * ldo] = sum[j];
            }
        }
    }
}

static bool supported_mat(const V4Layout & L) {
    if (L.N <= 0 || L.K <= 0 || L.K % 256 != 0 || L.r4 || L.r11) return false;
    switch (L.type) {
        case GGML_TYPE_Q4_K: return L.row || (L.g == 1 && L.W == 36 && L.rem == 0);
        case GGML_TYPE_Q5_K: return L.row || (L.g == 1 && L.W == 44 && L.rem == 0);
        case GGML_TYPE_Q6_K: return L.row || (L.g == 2 && L.W == 105 && (L.rem == 0 || (L.rem == 1 && L.W_tail == 53)));
        case GGML_TYPE_Q8_0: return L.row || (L.g == 2 && L.W == 17 && L.rem == 0);
        default: return false;
    }
}

template <ggml_type T, bool V4, bool FP16_IO>
static void launch_one(const FusedGrp & fg, const void * x, int64_t ldx, int64_t K, int nt, int64_t nsb_full, int x_trans, hipStream_t st) {
    const int64_t N = fg.c0[fg.n];
    const dim3 gr((unsigned) ((N + 63) / 64), (unsigned) ((nt + 63) / 64));
    k_gemm_fused_f16<T, V4, FP16_IO><<<gr, 256, 0, st>>>(fg, x, ldx, K, nt, nsb_full, x_trans);
    G9_CK(hipGetLastError());
}

template <bool FP16_IO>
static void dispatch_grp(ggml_type type, bool v4, const FusedGrp & fg, const void * x, int64_t ldx, int64_t K, int nt, int64_t nsb_full, int x_trans, hipStream_t st) {
    switch (type) {
#define G9_FF_C(T) case T: \
    if (v4) launch_one<T, true, FP16_IO>(fg, x, ldx, K, nt, nsb_full, x_trans, st); \
    else    launch_one<T, false, FP16_IO>(fg, x, ldx, K, nt, nsb_full, x_trans, st); \
    return;
        G9_FF_C(GGML_TYPE_Q4_K)
        G9_FF_C(GGML_TYPE_Q5_K)
        G9_FF_C(GGML_TYPE_Q6_K)
        G9_FF_C(GGML_TYPE_Q8_0)
#undef G9_FF_C
        default: throw std::runtime_error("gemm_f16_fused: unsupported type");
    }
}

// Launch fused FP16 GEMM for 1..4 matrices. Stacks into a single kernel launch whenever all
// matrices share (type, layout) and non-final members have N_j % 64 == 0 (all standard projections).
template <bool FP16_IO>
static void run(const DevMat * const * W, int nw, const void * x, int64_t ldx, void * const * out_ptrs, const int64_t * ldos, int nt, int x_trans, hipStream_t st) {
    const int64_t K = W[0]->L.K;
    bool can_stack = (nw > 1);
    for (int j = 0; j < nw; ++j) {
        if (j > 0 && (W[j]->L.type != W[0]->L.type || W[j]->L.row != W[0]->L.row)) can_stack = false;
        if (j + 1 < nw && (W[j]->L.N % 64 != 0)) can_stack = false;
    }
    if (can_stack) {
        FusedGrp fg{};
        fg.n = nw;
        fg.c0[0] = 0;
        for (int j = 0; j < nw; ++j) {
            fg.mat[j] = W[j]->mat(0);
            fg.row_bytes[j] = W[j]->L.row_bytes;
            fg.rg_bytes[j] = W[j]->L.rg_bytes;
            fg.c0[j + 1] = fg.c0[j] + W[j]->L.N;
            fg.out[j] = out_ptrs[j];
            fg.ldo[j] = ldos[j];
        }
        dispatch_grp<FP16_IO>(W[0]->L.type, !W[0]->L.row, fg, x, ldx, K, nt, W[0]->L.nsb_full, x_trans, st);
        return;
    }
    for (int j = 0; j < nw; ++j) {
        FusedGrp fg{};
        fg.n = 1;
        fg.mat[0] = W[j]->mat(0);
        fg.row_bytes[0] = W[j]->L.row_bytes;
        fg.rg_bytes[0] = W[j]->L.rg_bytes;
        fg.c0[0] = 0;
        fg.c0[1] = W[j]->L.N;
        fg.out[0] = out_ptrs[j];
        fg.ldo[0] = ldos[j];
        dispatch_grp<FP16_IO>(W[j]->L.type, !W[j]->L.row, fg, x, ldx, K, nt, W[j]->L.nsb_full, x_trans, st);
    }
}

} // namespace fused_f16
