// Included by gemm.hip after the shared dequant decoders.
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
template <int Width, bool IQ4 = false>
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

#define G9_SKINNY_TYPES(C) \
    C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) \
    C(GGML_TYPE_IQ4_XS) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q6_K) C(GGML_TYPE_Q8_0)

static bool skinny_supported(const V4Layout & L, int64_t ldx, int nt) {
    if (nt < 1 || nt > 16 || L.N <= 0 || L.K <= 0 || ldx < L.K) return false;
    switch (L.type) {
#define C(T) case T: return L.K % DQ<T>::qk == 0;
        G9_SKINNY_TYPES(C)
#undef C
        default: return false;
    }
}

enum class SkinnyRoute { None, Direct, Tile };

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
            k_skinny_tile<T, decltype(width)::value, V4><<<tiled_grid, 256, 0, st>>>(mat, p, x, ldx, out, ldo, nt);
            return;
        }
        if constexpr (!V4 && T == GGML_TYPE_IQ4_XS) {
            k_skinny_r4<decltype(width)::value, true><<<grid, 256, 0, st>>>(mat, p, x, ldx, out, ldo, nt);
        } else {
            if (L.r4) k_skinny_r4<decltype(width)::value><<<grid, 256, 0, st>>>(mat, p, x, ldx, out, ldo, nt);
            else k_skinny<T, decltype(width)::value, V4><<<grid, 256, 0, st>>>(mat, p, x, ldx, out, ldo, nt);
        }
    };
    if (nt == 1) launch(std::integral_constant<int, 1>{});
    else if (nt <= 4) launch(std::integral_constant<int, 4>{});
    else if (nt <= 8) launch(std::integral_constant<int, 8>{});
    else launch(std::integral_constant<int, 16>{});
    G9_CK(hipGetLastError());
}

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

#undef G9_SKINNY_TYPES
