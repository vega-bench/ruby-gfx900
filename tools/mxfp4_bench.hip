// mxfp4_bench: gfx900 (MI25 / WX 9100) MXFP4 MoE matvec microbenchmark using REAL NemoChonk-Nano-95B-A7B-Preview
// weights (blk.3.ffn_up_exps.weight [768, 4096, 512] & blk.3.ffn_down_exps.weight [4096, 768, 512]).
// Tests:
//   1. pk_f16   : aligned 4-block MX4 repack (w0 = 4x E8M0 scales, w1..16 = aligned qs) + 256-entry half2 LDS LUT + v_pk_fma_f16
//   2. f32_lut  : same aligned MX4 repack + 16-entry FP32 LUT + FP32 FMA
//   3. sdot4_q8 : same aligned MX4 repack + q8_1 activations + emulated gfx900 sdot4 (ggml vec_dot_mxfp4_q8_1 math)
// Runs on real NemoChonk G9_RSPLIT=0,1 half-expert shapes (up: 768->2048, down: 2048->768, 10 experts/layer)
// across 100% HBM2, 50% HBM2 + 50% zero-copy GTT, and 100% zero-copy GTT, for B=1 and B=4 columns.
// Verifies max abs/rel error & cosine similarity against exact CPU FP64 reference.
//
//   build: hipcc -O3 --offload-arch=gfx900 -ffp-contract=off tools/mxfp4_bench.hip -o mxfp4_bench
//   run:   ./mxfp4_bench /models/nemochonk/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <string>

#define CK(x) do { \
    hipError_t e_ = (x); \
    if (e_ != hipSuccess) { \
        fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); \
        exit(1); \
    } \
} while (0)

// Exact E2M1 table (* 2 as integers for kvalues_mxfp4, and exact float values)
static constexpr int8_t KVAL_MXFP4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};
static constexpr float E2M1_F32[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// ggml_e8m0_to_fp32: 2^(e - 127) (exact for e in 1..254; e==0 -> 2^-127 / 2 = subnormal 2^-128 or 0; ggml uses bit shift)
static __host__ __device__ __forceinline__ float e8m0_to_f32(uint8_t x) {
    uint32_t bits;
    if (x == 0) bits = 0x00400000u;        // 2^-127 * 0.5? ggml_e8m0_to_fp32(0) = 2^-127 (0x00400000 = 2^-127)
    else bits = (uint32_t) x << 23;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

// ---- Minimal GGUF tensor locator (mmap) ----
struct GgufTensor {
    std::string name;
    uint64_t ne[4] = {1, 1, 1, 1};
    uint32_t type = 0;
    uint64_t offset = 0;
};

struct SimpleGguf {
    const uint8_t * map = nullptr;
    size_t fsize = 0;
    size_t data_start = 0;
    int fd = -1;
    std::vector<GgufTensor> tensors;

    void open(const char * path) {
        fd = ::open(path, O_RDONLY);
        if (fd < 0) { perror("open"); exit(1); }
        struct stat st{};
        fstat(fd, &st);
        fsize = (size_t) st.st_size;
        map = (const uint8_t *) mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        if (map == MAP_FAILED) { perror("mmap"); exit(1); }
        size_t pos = 0;
        if (memcmp(map, "GGUF", 4) != 0) { fprintf(stderr, "bad GGUF magic\n"); exit(1); }
        pos = 4;
        auto rd = [&](auto & v) { memcpy(&v, map + pos, sizeof(v)); pos += sizeof(v); };
        auto rstr = [&]() -> std::string {
            uint64_t ln = 0; rd(ln);
            std::string s((const char *) (map + pos), (size_t) ln);
            pos += (size_t) ln;
            return s;
        };
        uint32_t ver = 0; uint64_t nt = 0, nkv = 0;
        rd(ver); rd(nt); rd(nkv);
        uint64_t align = 32;
        std::function<void(uint32_t)> skip_val = [&](uint32_t vt) {
            if (vt == 0 || vt == 1 || vt == 7) pos += 1;
            else if (vt == 2 || vt == 3) pos += 2;
            else if (vt == 4 || vt == 5 || vt == 6) pos += 4;
            else if (vt == 10 || vt == 11 || vt == 12) pos += 8;
            else if (vt == 8) { uint64_t ln = 0; rd(ln); pos += (size_t) ln; }
            else if (vt == 9) {
                uint32_t et = 0; uint64_t ln = 0; rd(et); rd(ln);
                for (uint64_t i = 0; i < ln; ++i) skip_val(et);
            } else { fprintf(stderr, "unknown gguf vtype %u\n", vt); exit(1); }
        };
        for (uint64_t i = 0; i < nkv; ++i) {
            std::string k = rstr();
            uint32_t vt = 0; rd(vt);
            if (k == "general.alignment" && vt == 4) { uint32_t a = 0; rd(a); align = a; }
            else skip_val(vt);
        }
        tensors.resize((size_t) nt);
        for (uint64_t i = 0; i < nt; ++i) {
            GgufTensor & t = tensors[i];
            t.name = rstr();
            uint32_t nd = 0; rd(nd);
            for (uint32_t d = 0; d < nd; ++d) rd(t.ne[d]);
            rd(t.type); rd(t.offset);
        }
        data_start = (pos + align - 1) & ~(align - 1);
    }

    const GgufTensor & find(const char * name) const {
        for (const auto & t : tensors) if (t.name == name) return t;
        fprintf(stderr, "tensor not found: %s\n", name); exit(1);
    }
    const uint8_t * ptr(const GgufTensor & t) const { return map + data_start + t.offset; }
    ~SimpleGguf() { if (map && map != MAP_FAILED) munmap((void *) map, fsize); if (fd >= 0) ::close(fd); }
};

// ---- Aligned MX4-v4 repack (128 weights = 4 MXFP4 blocks = 17 dwords/lane, 100% lossless, zero extra bytes) ----
// Inside a 64-row group (64 lanes), superblock sb (128 weights = 4 blocks b=0..3):
//   - word 0..3   (quad 0): lane-major uint4 = { e_packed (4x E8M0 bytes), b0_qs0, b0_qs1, b0_qs2 } -> NO! Even cleaner:
//   - quad 0..3 (16 words = 4 KiB/sb): 16 aligned nibble dwords of blocks 0..3 (4 dwords per block) -> 4 x uint4 loads!
//   - word 16   (1 word  = 256 B/sb) : e_packed = e0 | (e1<<8) | (e2<<16) | (e3<<24) -> 1 x uint32 load!
// Total = 17 * 256 = 4,352 bytes per (64-row group, 128-weight superblock). Exact same size as raw MXFP4!
static constexpr size_t MX4_SB_BYTES = 17 * 256;

static void repack_mxfp4_mx4(const uint8_t * raw_mxfp4, int K, int N, uint8_t * dst) {
    // raw_mxfp4: N rows of (K/32)*17 bytes
    const int nb_row = K / 32;
    const int nsb = K / 128;
    const int nrg = N / 64;
    const size_t raw_rb = (size_t) nb_row * 17;
    const size_t rg_bytes = (size_t) nsb * MX4_SB_BYTES;
    for (int rg = 0; rg < nrg; ++rg) {
        for (int sb = 0; sb < nsb; ++sb) {
            uint8_t * sbp = dst + (size_t) rg * rg_bytes + (size_t) sb * MX4_SB_BYTES;
            uint4 * q0 = (uint4 *) (sbp + 0 * 1024);
            uint4 * q1 = (uint4 *) (sbp + 1 * 1024);
            uint4 * q2 = (uint4 *) (sbp + 2 * 1024);
            uint4 * q3 = (uint4 *) (sbp + 3 * 1024);
            uint32_t * ep = (uint32_t *) (sbp + 4 * 1024);
            for (int lane = 0; lane < 64; ++lane) {
                const uint8_t * row = raw_mxfp4 + (size_t) (rg * 64 + lane) * raw_rb + (size_t) (sb * 4) * 17;
                uint32_t e4 = 0;
                uint4 qs[4];
                for (int b = 0; b < 4; ++b) {
                    const uint8_t * blk = row + b * 17;
                    e4 |= ((uint32_t) blk[0]) << (8 * b);
                    memcpy(&qs[b], blk + 1, 16);
                }
                q0[lane] = qs[0];
                q1[lane] = qs[1];
                q2[lane] = qs[2];
                q3[lane] = qs[3];
                ep[lane] = e4;
            }
        }
    }
}

// ---- Exact CPU FP64 reference matvec on raw MXFP4 ----
static void cpu_ref_mxfp4(const uint8_t * raw_mxfp4, int K, int N, const float * x, double * out) {
    const int nb_row = K / 32;
    const size_t raw_rb = (size_t) nb_row * 17;
    for (int r = 0; r < N; ++r) {
        const uint8_t * row = raw_mxfp4 + (size_t) r * raw_rb;
        double acc = 0.0;
        for (int b = 0; b < nb_row; ++b) {
            const uint8_t * blk = row + b * 17;
            const double d = (double) e8m0_to_f32(blk[0]);
            const float * xb = x + b * 32;
            double s = 0.0;
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = blk[1 + j];
                s += (double) E2M1_F32[q & 15] * (double) xb[j];
                s += (double) E2M1_F32[q >> 4] * (double) xb[j + 16];
            }
            acc += d * s;
        }
        out[r] = acc;
    }
}

// ---- q8_1 quantization (matching ggml) ----
struct BlockQ8_1 {
    __half2 ds;
    int8_t qs[32];
};
static void quantize_q8_1_cpu(const float * x, int K, BlockQ8_1 * out) {
    for (int b = 0; b < K / 32; ++b) {
        const float * xb = x + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(xb[i]));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        float sum = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const int q = (int) lrintf(xb[i] * id);
            out[b].qs[i] = (int8_t) std::max(-127, std::min(127, q));
            sum += out[b].qs[i];
        }
        out[b].ds = __halves2half2(__float2half(d), __float2half(d * sum));
    }
}

// ---- gfx900 inline sdot4 emulation (exact copy of src/kernels/g9_dot.h) ----
static __device__ __forceinline__ int g9_sdot4(int a, int b, int c) {
    int p0, p1, p2, p3;
    asm("v_mul_i32_i24_sdwa %0, sext(%1), sext(%2) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0 src1_sel:BYTE_0" : "=v"(p0) : "v"(a), "v"(b));
    asm("v_mul_i32_i24_sdwa %0, sext(%1), sext(%2) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1 src1_sel:BYTE_1" : "=v"(p1) : "v"(a), "v"(b));
    asm("v_mul_i32_i24_sdwa %0, sext(%1), sext(%2) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2 src1_sel:BYTE_2" : "=v"(p2) : "v"(a), "v"(b));
    asm("v_mul_i32_i24_sdwa %0, sext(%1), sext(%2) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3 src1_sel:BYTE_3" : "=v"(p3) : "v"(a), "v"(b));
    return c + p0 + p1 + p2 + p3;
}

static __device__ __forceinline__ __half2 pk_fma_f16(__half2 a, __half2 b, __half2 c) {
    __half2 r;
    asm("v_pk_fma_f16 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
}

// ---- Kernel 1: pk_f16 — 256-entry half2 LDS LUT + v_pk_fma_f16 (raw FP32 activations, zero q8_1 loss) ----
// Grid: (N / 64, K_exp), Block: 256 (4 waves/block split K over superblocks).
// Notice: each byte q in MXFP4 encodes (w[j], w[j+16]). We pack x[b*32+j] and x[b*32+j+16] into ONE __half2 in LDS!
// Then 1 byte-LUT read + 1 v_pk_fma_f16 computes TWO weights at once!
template <int B>
__global__ void __launch_bounds__(256)
k_mxfp4_pkf16(const uint8_t * const * __restrict__ exps, const int * __restrict__ ids,
              const float * __restrict__ x, float * __restrict__ out,
              int K, int N, int nsb, size_t rg_bytes) {
    __shared__ __half2 lut[256];
    __shared__ __half2 xs[B][2048 / 2];   // up to K=2048 -> 1024 half2 per column (8 KiB at B=4)
    __shared__ float red[B][4][64];

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    // Build 256-entry E2M1 pair LUT in LDS (1 thread per byte value 0..255!)
    {
        const float e2m1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
        lut[tid] = __halves2half2(__float2half(e2m1[tid & 15]), __float2half(e2m1[tid >> 4]));
    }
    // Load & pair x[c][b*32 + j] with x[c][b*32 + j + 16] into half2 in LDS
    const int nb = K >> 5;
    const int pairs_per_col = nb * 16;
    for (int c = 0; c < B; ++c) {
        const float * xc = x + (size_t) c * K;
        for (int i = tid; i < pairs_per_col; i += 256) {
            const int blk = i >> 4, j = i & 15;
            xs[c][i] = __halves2half2(__float2half(xc[blk * 32 + j]), __float2half(xc[blk * 32 + j + 16]));
        }
    }
    __syncthreads();

    const int z = blockIdx.y;
    const int eid = ids[z];
    const uint8_t * rg_p = exps[eid] + (size_t) blockIdx.x * rg_bytes;

    float acc[B];
#pragma unroll
    for (int c = 0; c < B; ++c) acc[c] = 0.0f;

    for (int sb = wave; sb < nsb; sb += 4) {
        const uint8_t * sbp = rg_p + (size_t) sb * MX4_SB_BYTES;
        const uint4 q0 = ((const uint4 *) (sbp + 0 * 1024))[lane];
        const uint4 q1 = ((const uint4 *) (sbp + 1 * 1024))[lane];
        const uint4 q2 = ((const uint4 *) (sbp + 2 * 1024))[lane];
        const uint4 q3 = ((const uint4 *) (sbp + 3 * 1024))[lane];
        const uint32_t e4 = ((const uint32_t *) (sbp + 4 * 1024))[lane];

        const uint4 qb[4] = {q0, q1, q2, q3};
#pragma unroll 1
        for (int b = 0; b < 4; ++b) {
            const float sc = e8m0_to_f32((uint8_t) (e4 >> (8 * b)));
            const uint32_t w[4] = {qb[b].x, qb[b].y, qb[b].z, qb[b].w};
            const int xoff = (sb * 4 + b) * 16;

            // Decode 16 half2 weights once across all B columns!
            __half2 hw[16];
#pragma unroll
            for (int iw = 0; iw < 4; ++iw) {
                const uint32_t u = w[iw];
                hw[iw * 4 + 0] = lut[u & 255u];
                hw[iw * 4 + 1] = lut[(u >> 8) & 255u];
                hw[iw * 4 + 2] = lut[(u >> 16) & 255u];
                hw[iw * 4 + 3] = lut[u >> 24];
            }
#pragma unroll
            for (int c = 0; c < B; ++c) {
                __half2 h0 = __halves2half2(__float2half(0.0f), __float2half(0.0f));
                __half2 h1 = h0;
                const __half2 * xc = &xs[c][xoff];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    h0 = pk_fma_f16(hw[2 * j + 0], xc[2 * j + 0], h0);
                    h1 = pk_fma_f16(hw[2 * j + 1], xc[2 * j + 1], h1);
                }
                const __half2 hs = __hadd2(h0, h1);
                acc[c] = fmaf(sc, __low2float(hs) + __high2float(hs), acc[c]);
            }
        }
    }

#pragma unroll
    for (int c = 0; c < B; ++c) red[c][wave][lane] = acc[c];
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
#pragma unroll
        for (int c = 0; c < B; ++c) {
            const float s = (red[c][0][lane] + red[c][1][lane]) + (red[c][2][lane] + red[c][3][lane]);
            out[((size_t) z * B + c) * N + row] = s;
        }
    }
}

// ---- Kernel 2: f32_lut — 16-entry FP32 LUT + FP32 FMA (zero half rounding) ----
template <int B>
__global__ void __launch_bounds__(256)
k_mxfp4_f32lut(const uint8_t * const * __restrict__ exps, const int * __restrict__ ids,
               const float * __restrict__ x, float * __restrict__ out,
               int K, int N, int nsb, size_t rg_bytes) {
    __shared__ float xs[B][2048];
    __shared__ float red[B][4][64];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    for (int c = 0; c < B; ++c) {
        const float * xc = x + (size_t) c * K;
        for (int i = tid; i < K; i += 256) xs[c][i] = xc[i];
    }
    __syncthreads();

    const int z = blockIdx.y;
    const uint8_t * rg_p = exps[ids[z]] + (size_t) blockIdx.x * rg_bytes;
    const float e2m1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    float acc[B];
#pragma unroll
    for (int c = 0; c < B; ++c) acc[c] = 0.0f;

    for (int sb = wave; sb < nsb; sb += 4) {
        const uint8_t * sbp = rg_p + (size_t) sb * MX4_SB_BYTES;
        const uint4 qb[4] = {
            ((const uint4 *) (sbp + 0 * 1024))[lane],
            ((const uint4 *) (sbp + 1 * 1024))[lane],
            ((const uint4 *) (sbp + 2 * 1024))[lane],
            ((const uint4 *) (sbp + 3 * 1024))[lane]
        };
        const uint32_t e4 = ((const uint32_t *) (sbp + 4 * 1024))[lane];
#pragma unroll 1
        for (int b = 0; b < 4; ++b) {
            const float sc = e8m0_to_f32((uint8_t) (e4 >> (8 * b)));
            const uint32_t w[4] = {qb[b].x, qb[b].y, qb[b].z, qb[b].w};
            const int xoff = (sb * 4 + b) * 32;
#pragma unroll
            for (int c = 0; c < B; ++c) {
                float s = 0.0f;
                const float * xc = &xs[c][xoff];
#pragma unroll
                for (int iw = 0; iw < 4; ++iw) {
                    const uint32_t u = w[iw];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t by = (u >> (8 * k)) & 255u;
                        const int j = iw * 4 + k;
                        s = fmaf(e2m1[by & 15], xc[j], s);
                        s = fmaf(e2m1[by >> 4], xc[j + 16], s);
                    }
                }
                acc[c] = fmaf(sc, s, acc[c]);
            }
        }
    }

#pragma unroll
    for (int c = 0; c < B; ++c) red[c][wave][lane] = acc[c];
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
#pragma unroll
        for (int c = 0; c < B; ++c) {
            out[((size_t) z * B + c) * N + row] = (red[c][0][lane] + red[c][1][lane]) + (red[c][2][lane] + red[c][3][lane]);
        }
    }
}

// ---- Kernel 3: sdot4_q8 — q8_1 activations + emulated gfx900 sdot4 (ggml reference style) ----
static __device__ __forceinline__ int tab16_i8(uint32_t nib4) {
    // 4 nibbles in low 4 bits of each byte -> 4 signed int8 kvalues_fp4 via byte permutes
    const int8_t kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    uint32_t r = (uint8_t) kv[nib4 & 15u];
    r |= ((uint32_t) (uint8_t) kv[(nib4 >> 8) & 15u]) << 8;
    r |= ((uint32_t) (uint8_t) kv[(nib4 >> 16) & 15u]) << 16;
    r |= ((uint32_t) (uint8_t) kv[(nib4 >> 24) & 15u]) << 24;
    return (int) r;
}

template <int B>
__global__ void __launch_bounds__(256)
k_mxfp4_sdot4(const uint8_t * const * __restrict__ exps, const int * __restrict__ ids,
              const BlockQ8_1 * __restrict__ y, float * __restrict__ out,
              int K, int N, int nsb, size_t rg_bytes) {
    __shared__ int yi[B][(2048 / 32) * 9];
    __shared__ float red[B][4][64];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int nb = K >> 5;
    for (int c = 0; c < B; ++c) {
        const int * ys = (const int *) (y + (size_t) c * nb);
        for (int i = tid; i < nb * 9; i += 256) yi[c][i] = ys[i];
    }
    __syncthreads();

    const int z = blockIdx.y;
    const uint8_t * rg_p = exps[ids[z]] + (size_t) blockIdx.x * rg_bytes;
    float acc[B];
#pragma unroll
    for (int c = 0; c < B; ++c) acc[c] = 0.0f;

    for (int sb = wave; sb < nsb; sb += 4) {
        const uint8_t * sbp = rg_p + (size_t) sb * MX4_SB_BYTES;
        const uint4 qb[4] = {
            ((const uint4 *) (sbp + 0 * 1024))[lane],
            ((const uint4 *) (sbp + 1 * 1024))[lane],
            ((const uint4 *) (sbp + 2 * 1024))[lane],
            ((const uint4 *) (sbp + 3 * 1024))[lane]
        };
        const uint32_t e4 = ((const uint32_t *) (sbp + 4 * 1024))[lane];
#pragma unroll 1
        for (int b = 0; b < 4; ++b) {
            const float sc = e8m0_to_f32((uint8_t) (e4 >> (8 * b))) * 0.5f;
            const uint32_t w[4] = {qb[b].x, qb[b].y, qb[b].z, qb[b].w};
            int qlo[4], qhi[4];
#pragma unroll
            for (int iw = 0; iw < 4; ++iw) {
                qlo[iw] = tab16_i8(w[iw] & 0x0F0F0F0Fu);
                qhi[iw] = tab16_i8((w[iw] >> 4) & 0x0F0F0F0Fu);
            }
            const int boff = (sb * 4 + b) * 9;
#pragma unroll
            for (int c = 0; c < B; ++c) {
                const int * yb = &yi[c][boff];
                int dot = 0;
#pragma unroll
                for (int iw = 0; iw < 4; ++iw) {
                    dot = g9_sdot4(qlo[iw], yb[1 + iw], dot);
                    dot = g9_sdot4(qhi[iw], yb[5 + iw], dot);
                }
                __half_raw hr; hr.x = (uint16_t) (yb[0] & 0xFFFFu);
                const float dy = __half2float(__half(hr));
                acc[c] = fmaf(sc * dy, (float) dot, acc[c]);
            }
        }
    }

#pragma unroll
    for (int c = 0; c < B; ++c) red[c][wave][lane] = acc[c];
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
#pragma unroll
        for (int c = 0; c < B; ++c) {
            out[((size_t) z * B + c) * N + row] = (red[c][0][lane] + red[c][1][lane]) + (red[c][2][lane] + red[c][3][lane]);
        }
    }
}

// ---- Kernel 4: pk_vperm — ZERO-LDS branchless v_perm_b32 E2M1->FP16 decode + v_pk_fma_f16! ----
// All 8 positive E2M1 FP16 values have low byte 0x00 and high bytes {0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46}.
// One __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, m4) decodes 4 magnitudes simultaneously with ZERO LDS bank conflicts!
static __device__ __forceinline__ uint32_t e2m1_hi4(uint32_t nib4) {
    const uint32_t hi = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, nib4 & 0x07070707u);
    return hi | ((nib4 & 0x08080808u) << 4);
}

template <int B>
__global__ void __launch_bounds__(256)
k_mxfp4_vperm(const uint8_t * const * __restrict__ exps, const int * __restrict__ ids,
              const float * __restrict__ x, float * __restrict__ out,
              int K, int N, int nsb, size_t rg_bytes) {
    __shared__ __half2 xs[B][2048 / 2];   // packed consecutive pairs: (x[2k], x[2k+1])!
    __shared__ float red[B][4][64];

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int pairs_per_col = K >> 1;
    for (int c = 0; c < B; ++c) {
        const float * xc = x + (size_t) c * K;
        for (int i = tid; i < pairs_per_col; i += 256) {
            xs[c][i] = __halves2half2(__float2half(xc[2 * i]), __float2half(xc[2 * i + 1]));
        }
    }
    __syncthreads();

    const int z = blockIdx.y;
    const uint8_t * rg_p = exps[ids[z]] + (size_t) blockIdx.x * rg_bytes;
    float acc[B];
#pragma unroll
    for (int c = 0; c < B; ++c) acc[c] = 0.0f;

    for (int sb = wave; sb < nsb; sb += 4) {
        const uint8_t * sbp = rg_p + (size_t) sb * MX4_SB_BYTES;
        const uint4 qb[4] = {
            ((const uint4 *) (sbp + 0 * 1024))[lane],
            ((const uint4 *) (sbp + 1 * 1024))[lane],
            ((const uint4 *) (sbp + 2 * 1024))[lane],
            ((const uint4 *) (sbp + 3 * 1024))[lane]
        };
        const uint32_t e4 = ((const uint32_t *) (sbp + 4 * 1024))[lane];
#pragma unroll 1
        for (int b = 0; b < 4; ++b) {
            const float sc = e8m0_to_f32((uint8_t) (e4 >> (8 * b)));
            const uint32_t w[4] = {qb[b].x, qb[b].y, qb[b].z, qb[b].w};
            const int xoff = (sb * 4 + b) * 16;   // 16 half2 = 32 elements: [0..7] = el 0..15, [8..15] = el 16..31

            __half2 hw_lo[8], hw_hi[8];
#pragma unroll
            for (int iw = 0; iw < 4; ++iw) {
                const uint32_t u = w[iw];
                const uint32_t hlo = e2m1_hi4(u & 0x0F0F0F0Fu);
                const uint32_t hhi = e2m1_hi4((u >> 4) & 0x0F0F0F0Fu);
                // Pack byte 0 & 1 of hlo as FP16 high bytes (low bytes = 0x00 via perm sel 0x0C):
                // perm(0, hlo, 0x010C000C) -> [0x00, b0, 0x00, b1] = half2(w0, w1)!
                const uint32_t p0 = __builtin_amdgcn_perm(0u, hlo, 0x01040004u);
                const uint32_t p1 = __builtin_amdgcn_perm(0u, hlo, 0x03040204u);
                const uint32_t p2 = __builtin_amdgcn_perm(0u, hhi, 0x01040004u);
                const uint32_t p3 = __builtin_amdgcn_perm(0u, hhi, 0x03040204u);
                hw_lo[2 * iw + 0] = __builtin_bit_cast(__half2, p0);
                hw_lo[2 * iw + 1] = __builtin_bit_cast(__half2, p1);
                hw_hi[2 * iw + 0] = __builtin_bit_cast(__half2, p2);
                hw_hi[2 * iw + 1] = __builtin_bit_cast(__half2, p3);
            }
#pragma unroll
            for (int c = 0; c < B; ++c) {
                __half2 h0 = __halves2half2(__float2half(0.0f), __float2half(0.0f));
                __half2 h1 = h0;
                const __half2 * xc = &xs[c][xoff];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    h0 = pk_fma_f16(hw_lo[j], xc[j], h0);
                    h1 = pk_fma_f16(hw_hi[j], xc[8 + j], h1);
                }
                const __half2 hs = __hadd2(h0, h1);
                acc[c] = fmaf(sc, __low2float(hs) + __high2float(hs), acc[c]);
            }
        }
    }

#pragma unroll
    for (int c = 0; c < B; ++c) red[c][wave][lane] = acc[c];
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
#pragma unroll
        for (int c = 0; c < B; ++c) {
            out[((size_t) z * B + c) * N + row] = (red[c][0][lane] + red[c][1][lane]) + (red[c][2][lane] + red[c][3][lane]);
        }
    }
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <NemoChonk-UD-Q4_K_XL-00001-of-00002.gguf>\n", argv[0]);
        return 1;
    }
    SimpleGguf gguf;
    gguf.open(argv[1]);
    const GgufTensor & t_up = gguf.find("blk.3.ffn_up_exps.weight");
    const GgufTensor & t_dn = gguf.find("blk.3.ffn_down_exps.weight");
    printf("Loaded real NemoChonk blk.3 MXFP4 experts:\n");
    printf("  up  : [%llu, %llu, %llu] type=%u\n", (unsigned long long) t_up.ne[0], (unsigned long long) t_up.ne[1], (unsigned long long) t_up.ne[2], t_up.type);
    printf("  down: [%llu, %llu, %llu] type=%u\n", (unsigned long long) t_dn.ne[0], (unsigned long long) t_dn.ne[1], (unsigned long long) t_dn.ne[2], t_dn.type);

    hipDeviceProp_t prop{};
    CK(hipGetDeviceProperties(&prop, 0));
    printf("GPU 0: %s (%s, %d CUs)\n\n", prop.name, prop.gcnArchName, prop.multiProcessorCount);

    constexpr int NE_LOAD = 64;   // 64 real experts (~52 MiB per tensor, beats L2 and L3)
    constexpr int K_ACTIVE = 10;  // top-10 routed experts per token
    constexpr int REPS = 11, ITERS = 10;

    struct Shape { const char * name; const GgufTensor * t; int K; int N; };
    // G9_RSPLIT=0,1 half-expert shapes on 1 card: up [768 -> 2048], down [2048 -> 768]
    const Shape shapes[2] = {
        {"up   (768->2048, half-exp)", &t_up, 768, 2048},
        {"down (2048->768, half-exp)", &t_dn, 2048, 768},
    };

    hipStream_t st{};
    CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));

    for (const Shape & sh : shapes) {
        const int K = sh.K, N = sh.N;
        const int nsb = K / 128, nrg = N / 64;
        const size_t rg_bytes = (size_t) nsb * MX4_SB_BYTES;
        const size_t mat_bytes = (size_t) nrg * rg_bytes;
        const size_t pool_bytes = (size_t) NE_LOAD * mat_bytes;

        // Slice first half of full tensor (rows 0..2047 for up, cols 0..2047 for down) for NE_LOAD real experts.
        const uint8_t * raw_all = gguf.ptr(*sh.t);
        const int full_K = (int) sh.t->ne[0], full_N = (int) sh.t->ne[1];
        const size_t full_rb = (size_t) (full_K / 32) * 17;
        const size_t cut_rb = (size_t) (K / 32) * 17;
        std::vector<uint8_t> raw_cut((size_t) NE_LOAD * N * cut_rb);
        for (int e = 0; e < NE_LOAD; ++e) {
            const uint8_t * em = raw_all + (size_t) e * full_N * full_rb;
            uint8_t * dst = raw_cut.data() + (size_t) e * N * cut_rb;
            for (int r = 0; r < N; ++r) memcpy(dst + (size_t) r * cut_rb, em + (size_t) r * full_rb, cut_rb);
        }

        // Pack into HBM2 and mapped non-coherent pinned GTT.
        unsigned hflags = hipHostMallocMapped | hipHostMallocPortable;
#ifdef hipHostMallocNonCoherent
        hflags |= hipHostMallocNonCoherent;
#endif
        void * h_gtt = nullptr, * d_gtt_v = nullptr, * d_hbm_v = nullptr;
        CK(hipHostMalloc(&h_gtt, pool_bytes, hflags));
        CK(hipHostGetDevicePointer(&d_gtt_v, h_gtt, 0));
        CK(hipMalloc(&d_hbm_v, pool_bytes));
        for (int e = 0; e < NE_LOAD; ++e) {
            repack_mxfp4_mx4(raw_cut.data() + (size_t) e * N * cut_rb, K, N, (uint8_t *) h_gtt + (size_t) e * mat_bytes);
        }
        CK(hipMemcpy(d_hbm_v, h_gtt, pool_bytes, hipMemcpyHostToDevice));

        // 3 pointer tables: 100% HBM2, 50% HBM2 + 50% GTT, 100% GTT zero-copy.
        const uint8_t ** d_ptrs[3] = {};
        const char * pnames[3] = {"100% HBM2", "50% HBM / 50% GTT", "100% GTT zero-copy"};
        for (int p = 0; p < 3; ++p) {
            std::vector<const uint8_t *> hp(NE_LOAD);
            for (int e = 0; e < NE_LOAD; ++e) {
                const bool in_hbm = (p == 0) || (p == 1 && (e % 2 == 0));
                hp[e] = (const uint8_t *) (in_hbm ? d_hbm_v : d_gtt_v) + (size_t) e * mat_bytes;
            }
            CK(hipMalloc(&d_ptrs[p], NE_LOAD * sizeof(const uint8_t *)));
            CK(hipMemcpy(d_ptrs[p], hp.data(), NE_LOAD * sizeof(const uint8_t *), hipMemcpyHostToDevice));
        }

        // Random realistic input activations (B=4 columns) + q8_1 quantized copy.
        std::vector<float> hx(4 * K);
        uint32_t rng = 0x13579bdfu;
        for (int i = 0; i < 4 * K; ++i) {
            rng = rng * 1664525u + 1013904223u;
            hx[i] = ((float) (int32_t) rng / 2147483648.0f) * 1.5f;
        }
        std::vector<BlockQ8_1> hy(4 * (K / 32));
        for (int c = 0; c < 4; ++c) quantize_q8_1_cpu(hx.data() + c * K, K, hy.data() + c * (K / 32));

        float * d_x = nullptr, * d_out = nullptr;
        BlockQ8_1 * d_y = nullptr;
        int * d_ids = nullptr;
        CK(hipMalloc(&d_x, hx.size() * sizeof(float)));
        CK(hipMalloc(&d_y, hy.size() * sizeof(BlockQ8_1)));
        CK(hipMalloc(&d_out, (size_t) K_ACTIVE * 4 * N * sizeof(float)));
        CK(hipMalloc(&d_ids, (size_t) ITERS * K_ACTIVE * sizeof(int)));
        CK(hipMemcpy(d_x, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice));
        CK(hipMemcpy(d_y, hy.data(), hy.size() * sizeof(BlockQ8_1), hipMemcpyHostToDevice));

        std::vector<int> h_ids(ITERS * K_ACTIVE);
        for (int i = 0; i < ITERS * K_ACTIVE; ++i) h_ids[i] = (i * 7 + 3) % NE_LOAD;
        CK(hipMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int), hipMemcpyHostToDevice));

        // CPU FP64 reference on first 10 experts, col 0.
        std::vector<double> ref(K_ACTIVE * N);
        for (int z = 0; z < K_ACTIVE; ++z) {
            cpu_ref_mxfp4(raw_cut.data() + (size_t) h_ids[z] * N * cut_rb, K, N, hx.data(), ref.data() + z * N);
        }

        auto check_err = [&](const char * kname, int B) {
            std::vector<float> got((size_t) K_ACTIVE * B * N);
            CK(hipMemcpy(got.data(), d_out, got.size() * sizeof(float), hipMemcpyDeviceToHost));
            double dot = 0, na = 0, nb = 0, max_abs = 0;
            for (int z = 0; z < K_ACTIVE; ++z) {
                for (int r = 0; r < N; ++r) {
                    const double a = ref[z * N + r], b = got[(z * B + 0) * N + r];
                    dot += a * b; na += a * a; nb += b * b;
                    max_abs = std::max(max_abs, fabs(a - b));
                }
            }
            const double cos_sim = dot / (sqrt(na) * sqrt(nb) + 1e-30);
            printf("  [parity %s B=%d] cos=%.7f  max_abs=%.5f\n", kname, B, cos_sim, max_abs);
        };

        printf("=== %s | 10 active experts (%.2f MiB/layer on 1 card) ===\n", sh.name, (K_ACTIVE * mat_bytes) / (double) (1ULL << 20));
        printf("%-10s | %-18s | B=1: us (eff GB/s)   | B=4: us (eff GB/s)\n", "kernel", "placement");
        printf("-----------+--------------------+----------------------+----------------------\n");

        auto bench_k = [&](const char * kname, int kind, int p) {
            double us1 = 0, us4 = 0;
            for (int bi = 0; bi < 2; ++bi) {
                const int B = bi == 0 ? 1 : 4;
                auto launch = [&](int it) {
                    const int * ids = d_ids + it * K_ACTIVE;
                    const dim3 grid(nrg, K_ACTIVE);
                    if (kind == 0) {
                        if (B == 1) k_mxfp4_pkf16<1><<<grid, 256, 0, st>>>(d_ptrs[p], ids, d_x, d_out, K, N, nsb, rg_bytes);
                        else        k_mxfp4_pkf16<4><<<grid, 256, 0, st>>>(d_ptrs[p], ids, d_x, d_out, K, N, nsb, rg_bytes);
                    } else if (kind == 1) {
                        if (B == 1) k_mxfp4_vperm<1><<<grid, 256, 0, st>>>(d_ptrs[p], ids, d_x, d_out, K, N, nsb, rg_bytes);
                        else        k_mxfp4_vperm<4><<<grid, 256, 0, st>>>(d_ptrs[p], ids, d_x, d_out, K, N, nsb, rg_bytes);
                    } else if (kind == 2) {
                        if (B == 1) k_mxfp4_f32lut<1><<<grid, 256, 0, st>>>(d_ptrs[p], ids, d_x, d_out, K, N, nsb, rg_bytes);
                        else        k_mxfp4_f32lut<4><<<grid, 256, 0, st>>>(d_ptrs[p], ids, d_x, d_out, K, N, nsb, rg_bytes);
                    } else {
                        if (B == 1) k_mxfp4_sdot4<1><<<grid, 256, 0, st>>>(d_ptrs[p], ids, d_y, d_out, K, N, nsb, rg_bytes);
                        else        k_mxfp4_sdot4<4><<<grid, 256, 0, st>>>(d_ptrs[p], ids, d_y, d_out, K, N, nsb, rg_bytes);
                    }
                };
                launch(0);
                CK(hipStreamSynchronize(st));
                if (p == 0) check_err(kname, B);
                std::vector<double> ts;
                for (int rep = 0; rep < REPS; ++rep) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int it = 0; it < ITERS; ++it) launch(it);
                    CK(hipStreamSynchronize(st));
                    const auto t1 = std::chrono::steady_clock::now();
                    ts.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / ITERS);
                }
                if (B == 1) us1 = median(ts);
                else us4 = median(ts);
            }
            const double bytes = (double) K_ACTIVE * mat_bytes;
            printf("%-10s | %-18s | %6.1f us (%5.1f GB/s) | %6.1f us (%5.1f GB/s)\n",
                   kname, pnames[p], us1, (bytes / (us1 * 1e-6)) / 1e9, us4, (bytes / (us4 * 1e-6)) / 1e9);
        };

        for (int kind = 0; kind < 4; ++kind) {
            const char * kn = kind == 0 ? "pk_f16" : kind == 1 ? "pk_vperm" : kind == 2 ? "f32_lut" : "sdot4_q8";
            for (int p = 0; p < 3; ++p) bench_k(kn, kind, p);
        }
        printf("\n");

        CK(hipFree(d_x)); CK(hipFree(d_y)); CK(hipFree(d_out)); CK(hipFree(d_ids));
        for (int p = 0; p < 3; ++p) CK(hipFree(d_ptrs[p]));
        CK(hipFree(d_hbm_v));
        CK(hipHostFree(h_gtt));
    }

    CK(hipStreamDestroy(st));
    return 0;
}
