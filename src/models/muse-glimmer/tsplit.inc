// Tensor split for Glimmer over two cards (G9_TSPLIT=a,b) or more (a,b,c,d), included by glimmer.hip (inside namespace g9).
//
// More than two cards (the end of this file, GlTsCommN): the same scheme, each rank with 1 / N of the q heads and a worker thread a
// rank past 0. Fewer KV heads than ranks: neighbours hold a copy of the same one (TensorSlice::rep). The FFN is cut in whole ggml
// super-blocks, so ranks may differ by one (gl_ff_cut). The sums go through CommN (core/comm_n.h: a butterfly, the same bits on all
// ranks), followed by the one-card norm kernels; the fused kernels below exchange with one peer and are the two-card split's.
//
// The same scheme as qwen3.8-27b/tsplit.inc (Qwen35's), cut down to what a dense attention model needs: two Glimmer
// objects ("ranks"), each a half-width copy (glimmer_ts_config / glimmer_ts_slice, tsplit_cut.h). The residual stream,
// the norms and so every layer's input are mirrored; only the attention output projection and the FFN down projection
// give partial rows, which ts_sum adds after each (two all-reduces a layer). Rank 0 is the object the tools hold; it runs
// each public call on the caller's thread while a worker thread runs the same call on rank 1. Only rank 0 has the lm head.
//
// The all-reduce: one kernel a rank: its blocks copy their share of x out, raise a flag each, spin for the peer's flag of the
// same block, add. Both ranks add the same two fp32 numbers, so their results are bit-identical and the mirrored residual
// cannot drift. Where the buffers live (G9_RS_P2P, qwen3.8-27b/rs_p2p.inc's scheme, Wave 10):
//   2 (default) symmetric: rank q's slots and flags in card q^1's VRAM (uncached, else fine-grained) when each card reaches the
//               other's: the writer's stores go over P2P (posted writes), the reader polls and reads its own memory. Two MI25s
//               with a 16 GiB BAR each (toaster) reach each other; on the 27B row split this cut 0.17 - 1.07 ms a decode pass.
//   1 one way: only the rank whose card reaches the other's moves its buffers (rank 1 when both do).
//   0 pinned host memory for both (Wave 1: no peer copies, they fault on a box with a 16 GB BAR on one card only).
// Only pointers change: the kernel, slots, sequence numbers, deadline and sum order are the host path's. err stays in host
// memory (the host reads it: check()).

constexpr int GTS_NB = 64;                        // blocks of the all-reduce kernel at most (each with its own flag)
constexpr int GTS_FS = 16;                        // ints between flags (a cache line)
constexpr size_t GTS_FLOATS = (size_t) 1 << 22;   // floats a launch (16 MiB); covers 1024 x 6656 halves in 1 launch
constexpr size_t GTS_HALVES = GTS_FLOATS * 2;     // halves a launch in the same 16 MiB slot (prefill fp16 all-reduce)
static_assert(GLTS_SLOT_BYTES == GTS_FLOATS * 4 && GLTS_SLOT_FLAGS == GTS_NB * GTS_FS, "the slots as dflash2.hip finds them");

// the peer's flag has not reached sum seq yet. Sequence numbers wrap: the difference is taken unsigned (a signed one that overflows
// is undefined, and the compiler may turn have - seq < 0 into have < seq)
static __device__ __forceinline__ bool gl_ts_behind(int have, int seq) { return (int32_t) ((uint32_t) have - (uint32_t) seq) < 0; }

__global__ void __launch_bounds__(256) k_gl_ts_sum(float * __restrict__ x, float * __restrict__ mine, const float * __restrict__ other,
        int n, int * f_mine, const int * f_other, DInt seq_, int * err, unsigned long long limit) {
    const int seq = seq_.get(dint_base(g_gl_step.seq)), sl = seq & 1;
    mine += sl * GTS_FLOATS; other += sl * GTS_FLOATS; f_mine += sl * (GTS_NB * GTS_FS); f_other += sl * (GTS_NB * GTS_FS);
    const int n4 = n / 4, ch = (n4 + (int) gridDim.x - 1) / (int) gridDim.x;
    const int lo = (int) blockIdx.x * ch, hi = min(n4, lo + ch), tid = threadIdx.x;
    for (int i = lo + tid; i < hi; i += 256) ((float4 *) mine)[i] = ((const float4 *) x)[i];
    if (blockIdx.x == 0 && tid < n - 4 * n4) mine[4 * n4 + tid] = x[4 * n4 + tid];
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        *(volatile int *) (f_mine + blockIdx.x * GTS_FS) = seq;
        __threadfence_system();
        const volatile int * fo = f_other + blockIdx.x * GTS_FS;
        const unsigned long long t0 = wall_clock64();
        while (gl_ts_behind(*fo, seq)) {
            __builtin_amdgcn_s_sleep(2);
            if (wall_clock64() - t0 > limit) { *(volatile int *) err = seq; break; }   // never hang the card
        }
    }
    __syncthreads();
    __threadfence_system();
    for (int i = lo + tid; i < hi; i += 256) {
        const float4 a = ((const float4 *) x)[i], b = ((const float4 *) other)[i];
        ((float4 *) x)[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
    if (blockIdx.x == 0 && tid < n - 4 * n4) x[4 * n4 + tid] += other[4 * n4 + tid];
}

// prefill fp16 all-reduce: transfers x_in (__half, half the PCIe bytes of fp32) in contiguous per-block PCIe bursts
// and writes the exact fp32 sum into out. Exact for fp16 GEMM outputs, no fp16 overflow on the sum, bit-identical.
__global__ void __launch_bounds__(256) k_gl_ts_sum_h(const __half * __restrict__ x_in, float * __restrict__ out,
        __half * __restrict__ mine, const __half * __restrict__ other,
        int n, int * f_mine, const int * f_other, int seq, int * err, unsigned long long limit) {
    const int sl = seq & 1;
    mine += sl * GTS_HALVES; other += sl * GTS_HALVES; f_mine += sl * (GTS_NB * GTS_FS); f_other += sl * (GTS_NB * GTS_FS);
    const int n8 = n / 8, ch = (n8 + (int) gridDim.x - 1) / (int) gridDim.x;
    const int lo = (int) blockIdx.x * ch, hi = min(n8, lo + ch), tid = threadIdx.x;
    for (int i = lo + tid; i < hi; i += 256) ((uint4 *) mine)[i] = ((const uint4 *) x_in)[i];
    if (blockIdx.x == 0 && tid < n - 8 * n8) mine[8 * n8 + tid] = x_in[8 * n8 + tid];
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        *(volatile int *) (f_mine + blockIdx.x * GTS_FS) = seq;
        __threadfence_system();
        const volatile int * fo = f_other + blockIdx.x * GTS_FS;
        const unsigned long long t0 = wall_clock64();
        while (gl_ts_behind(*fo, seq)) {
            __builtin_amdgcn_s_sleep(2);
            if (wall_clock64() - t0 > limit) { *(volatile int *) err = seq; break; }   // never hang the card
        }
    }
    __syncthreads();
    __threadfence_system();
    for (int i = lo + tid; i < hi; i += 256) {
        const uint4 a = ((const uint4 *) x_in)[i], b = ((const uint4 *) other)[i];
        const __half2 * ah = (const __half2 *) &a, * bh = (const __half2 *) &b;
        float4 o0, o1;
        { const float2 fa = __half22float2(ah[0]), fb = __half22float2(bh[0]); o0.x = fa.x + fb.x; o0.y = fa.y + fb.y; }
        { const float2 fa = __half22float2(ah[1]), fb = __half22float2(bh[1]); o0.z = fa.x + fb.x; o0.w = fa.y + fb.y; }
        { const float2 fa = __half22float2(ah[2]), fb = __half22float2(bh[2]); o1.x = fa.x + fb.x; o1.y = fa.y + fb.y; }
        { const float2 fa = __half22float2(ah[3]), fb = __half22float2(bh[3]); o1.z = fa.x + fb.x; o1.w = fa.y + fb.y; }
        ((float4 *) out)[2 * i]     = o0;
        ((float4 *) out)[2 * i + 1] = o1;
    }
    if (blockIdx.x == 0 && tid < n - 8 * n8) out[8 * n8 + tid] = __half2float(x_in[8 * n8 + tid]) + __half2float(other[8 * n8 + tid]);
}

// fused P2P all-reduce + post-norm + residual add + next-norm (decode & verify, nt <= GTS_NB, E % 32 == 0).
// Keeps t_in in registers across the P2P sync (zero write/read of summed t_ in HBM, 1 launch instead of 2).
// P2P_F16: exchanges partial rows in fp16 (half the PCIe bytes; both ranks round locally to fp16 before adding so
// both ranks and decode/forward_n stay bit-for-bit identical). OUT_MODE: 0 = f32, 2 = f32 + q8_1, 3 = w4y direct.
template <int OUT_MODE, bool P2P_F16 = false>
__global__ void __launch_bounds__(MBS) k_gl_ts_mix_row4(
        const float * __restrict__ xi, const float * __restrict__ t_in,
        void * __restrict__ mine_v, const void * __restrict__ other_v,
        int * f_mine, const int * f_other, DInt seq_, int * err, unsigned long long limit,
        const float * __restrict__ wp, float eps1, float * __restrict__ xo,
        const float * __restrict__ wn, float eps2, void * __restrict__ yv,
        gl_q8_1 * __restrict__ yq, uint32_t * __restrict__ ylg, int n, int nt, int ntl) {
    __shared__ float sh[MBS / 64];
    const int seq = seq_.get(dint_base(g_gl_step.seq)), sl = seq & 1;
    f_mine += sl * (GTS_NB * GTS_FS); f_other += sl * (GTS_NB * GTS_FS);
    const int tk = blockIdx.x, tid = threadIdx.x;
    const int n4 = n >> 2;
    const int64_t ro4 = (int64_t) tk * n4;
    const float4 * tf4 = (const float4 *) t_in + ro4;
    float4 * m4 = P2P_F16 ? nullptr : ((float4 *) ((float *) mine_v + sl * GTS_FLOATS) + ro4);
    const float4 * o4 = P2P_F16 ? nullptr : ((const float4 *) ((const float *) other_v + sl * GTS_FLOATS) + ro4);
    uint2 * mh4 = P2P_F16 ? ((uint2 *) ((__half *) mine_v + sl * GTS_HALVES) + ro4) : nullptr;
    const uint2 * oh4 = P2P_F16 ? ((const uint2 *) ((const __half *) other_v + sl * GTS_HALVES) + ro4) : nullptr;
    float4 buf[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i4 = tid + j * MBS;
        if (i4 < n4) {
            const float4 a = tf4[i4];
            if constexpr (P2P_F16) {
                const __half2 h0 = __floats2half2_rn(a.x, a.y);
                const __half2 h1 = __floats2half2_rn(a.z, a.w);
                mh4[i4] = make_uint2(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1));
                const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                buf[j] = make_float4(f0.x, f0.y, f1.x, f1.y);
            } else {
                buf[j] = a;
                m4[i4] = a;
            }
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        *(volatile int *) (f_mine + tk * GTS_FS) = seq;
        __threadfence_system();
        const volatile int * fo = f_other + tk * GTS_FS;
        const unsigned long long t0 = wall_clock64();
        while (gl_ts_behind(*fo, seq)) {
            __builtin_amdgcn_s_sleep(2);
            if (wall_clock64() - t0 > limit) { *(volatile int *) err = seq; break; }
        }
    }
    __syncthreads();
    __threadfence_system();

    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i4 = tid + j * MBS;
        if (i4 < n4) {
            float4 b;
            if constexpr (P2P_F16) {
                const uint2 ub = oh4[i4];
                const float2 f0 = __half22float2(__builtin_bit_cast(__half2, ub.x));
                const float2 f1 = __half22float2(__builtin_bit_cast(__half2, ub.y));
                b = make_float4(f0.x, f0.y, f1.x, f1.y);
            } else {
                b = o4[i4];
            }
            const float4 a = make_float4(buf[j].x + b.x, buf[j].y + b.y, buf[j].z + b.z, buf[j].w + b.w);
            buf[j] = a;
            s += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
        }
    }
    const float4 * xi4 = (const float4 *) xi + ro4;
    const float4 * wp4 = (const float4 *) wp;
    float4 xib[4], wpb[4];
    // Preload xi4/wp4 ahead of the first block reduction (g9_lsync leaves global loads in flight across barriers)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i4 = tid + j * MBS;
        if (i4 < n4) { xib[j] = xi4[i4]; wpb[j] = wp4[i4]; }
    }
    s = gl_block_sum<MBS>(s, sh);
    const float r1 = rsqrtf(s / n + eps1);

    float4 * xo4 = (float4 *) xo + ro4;
    float s2 = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i4 = tid + j * MBS;
        if (i4 < n4) {
            const float4 x = xib[j], w = wpb[j];
            const float4 v = make_float4(x.x + (buf[j].x * r1) * w.x, x.y + (buf[j].y * r1) * w.y,
                                         x.z + (buf[j].z * r1) * w.z, x.w + (buf[j].w * r1) * w.w);
            buf[j] = v;
            xo4[i4] = v;
            s2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    const float4 * wn4 = (const float4 *) wn;
    float4 wnb[4];
    // Preload wn4 ahead of the second block reduction (xib/wpb are dead: 32 VGPRs live across barrier)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i4 = tid + j * MBS;
        if (i4 < n4) wnb[j] = wn4[i4];
    }
    s2 = gl_block_sum<MBS>(s2, sh);
    const float r2 = rsqrtf(s2 / n + eps2);

    float4 * yf4 = (OUT_MODE == 0 || OUT_MODE == 2) ? (float4 *) yv + ro4 : nullptr;
    if constexpr (OUT_MODE == 2) yq += (int64_t) tk * (n >> 5);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i4 = tid + j * MBS;
        if (i4 < n4) {
            const float4 w = wnb[j];
            const float4 yi = make_float4((buf[j].x * r2) * w.x, (buf[j].y * r2) * w.y,
                                          (buf[j].z * r2) * w.z, (buf[j].w * r2) * w.w);
            if constexpr (OUT_MODE == 0 || OUT_MODE == 2) {
                yf4[i4] = yi;
                if constexpr (OUT_MODE == 2) {
                    const int b = i4 >> 3, c = tid & 7;
                    float amax = fmaxf(fmaxf(fabsf(yi.x), fabsf(yi.y)), fmaxf(fabsf(yi.z), fabsf(yi.w)));
#pragma unroll
                    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 8));
                    const float d = amax / 127.0f;
                    const int8_t q0 = amax == 0.0f ? 0 : (int8_t) roundf(yi.x / d);
                    const int8_t q1 = amax == 0.0f ? 0 : (int8_t) roundf(yi.y / d);
                    const int8_t q2 = amax == 0.0f ? 0 : (int8_t) roundf(yi.z / d);
                    const int8_t q3 = amax == 0.0f ? 0 : (int8_t) roundf(yi.w / d);
                    int sum = (int) q0 + (int) q1 + (int) q2 + (int) q3;
#pragma unroll
                    for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 8);
                    gl_q8_1 * bq = yq + b;
                    bq->qs[4 * c] = q0; bq->qs[4 * c + 1] = q1; bq->qs[4 * c + 2] = q2; bq->qs[4 * c + 3] = q3;
                    if (c == 0) bq->ds = make_half2(d, d * sum);
                }
            } else if constexpr (OUT_MODE == 3) {
                glw4::store_f4(yi, ylg, i4 >> 3, tk, ntl, nt, tid & 7);
            } else if constexpr (OUT_MODE == 4) {
                glw4::store_f4_h(yi, ylg, i4 >> 3, tk, ntl, nt, tid & 7);
            }
        }
    }
}

// fused P2P fp16 all-reduce + post-norm + residual add + next-norm (prefill pf_f16, nt * E <= GTS_HALVES, E % 32 == 0).
// Eliminates the intermediate fp32 t_ buffer (54 MB HBM traffic/call at nt=1024) and runs in 1 launch instead of 3.
// OUT_MODE: 1 = fp16 xn_, 2 = f32 xn_ + q8_1 (final layer).
template <int OUT_MODE>
static __device__ __forceinline__ void gl_ts_mix_h_rows(
        const float * __restrict__ xi, const __half * __restrict__ x_in, const __half * __restrict__ other,
        const float * __restrict__ wp, float eps1, float * __restrict__ xo,
        const float * __restrict__ wn, float eps2, void * __restrict__ yv,
        gl_q8_1 * __restrict__ yq, int n, int r0, int r1_row, float * sh) {
    const int tid = threadIdx.x;
    const int n8 = n >> 3, n4 = n >> 2;
    const float4 * wp4 = (const float4 *) wp;
    const float4 * wn4 = (const float4 *) wn;
    for (int tk = r0; tk < r1_row; ++tk) {
        const int64_t ro4 = (int64_t) tk * n4;
        const int64_t ro8 = (int64_t) tk * n8;
        const uint4 * ah8 = (const uint4 *) x_in + ro8;
        const uint4 * bh8 = (const uint4 *) other + ro8;
        float4 buf[4];
        float s = 0.0f;
        // Read 8 halves (16 bytes, uint4) per iteration from uncached P2P VRAM / host RAM
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i8 = tid + j * MBS;
            if (i8 < n8) {
                const uint4 ua = ah8[i8], ub = bh8[i8];
                const float2 fa0 = __half22float2(__builtin_bit_cast(__half2, ua.x));
                const float2 fa1 = __half22float2(__builtin_bit_cast(__half2, ua.y));
                const float2 fa2 = __half22float2(__builtin_bit_cast(__half2, ua.z));
                const float2 fa3 = __half22float2(__builtin_bit_cast(__half2, ua.w));
                const float2 fb0 = __half22float2(__builtin_bit_cast(__half2, ub.x));
                const float2 fb1 = __half22float2(__builtin_bit_cast(__half2, ub.y));
                const float2 fb2 = __half22float2(__builtin_bit_cast(__half2, ub.z));
                const float2 fb3 = __half22float2(__builtin_bit_cast(__half2, ub.w));
                const float4 a0 = make_float4(fa0.x + fb0.x, fa0.y + fb0.y, fa1.x + fb1.x, fa1.y + fb1.y);
                const float4 a1 = make_float4(fa2.x + fb2.x, fa2.y + fb2.y, fa3.x + fb3.x, fa3.y + fb3.y);
                buf[2 * j]     = a0;
                buf[2 * j + 1] = a1;
                s += a0.x * a0.x + a0.y * a0.y + a0.z * a0.z + a0.w * a0.w;
                s += a1.x * a1.x + a1.y * a1.y + a1.z * a1.z + a1.w * a1.w;
            }
        }
        s = gl_block_sum<MBS>(s, sh);
        const float r1 = rsqrtf(s / n + eps1);

        const float4 * xi4 = (const float4 *) xi + ro4;
        float4 * xo4 = (float4 *) xo + ro4;
        float s2 = 0.0f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i8 = tid + j * MBS;
            if (i8 < n8) {
                const int i40 = 2 * i8, i41 = 2 * i8 + 1;
                const float4 x0 = xi4[i40], w0 = wp4[i40];
                const float4 x1 = xi4[i41], w1 = wp4[i41];
                const float4 v0 = make_float4(x0.x + (buf[2 * j].x * r1) * w0.x, x0.y + (buf[2 * j].y * r1) * w0.y,
                                              x0.z + (buf[2 * j].z * r1) * w0.z, x0.w + (buf[2 * j].w * r1) * w0.w);
                const float4 v1 = make_float4(x1.x + (buf[2 * j + 1].x * r1) * w1.x, x1.y + (buf[2 * j + 1].y * r1) * w1.y,
                                              x1.z + (buf[2 * j + 1].z * r1) * w1.z, x1.w + (buf[2 * j + 1].w * r1) * w1.w);
                buf[2 * j]     = v0;
                buf[2 * j + 1] = v1;
                xo4[i40] = v0;
                xo4[i41] = v1;
                s2 += v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w;
                s2 += v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
            }
        }
        s2 = gl_block_sum<MBS>(s2, sh);
        const float r2 = rsqrtf(s2 / n + eps2);

        if constexpr (OUT_MODE == 1) {
            uint4 * yh8 = (uint4 *) yv + ro8;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int i8 = tid + j * MBS;
                if (i8 < n8) {
                    const int i40 = 2 * i8, i41 = 2 * i8 + 1;
                    const float4 w0 = wn4[i40], w1 = wn4[i41];
                    const float4 y0 = make_float4((buf[2 * j].x * r2) * w0.x, (buf[2 * j].y * r2) * w0.y,
                                                  (buf[2 * j].z * r2) * w0.z, (buf[2 * j].w * r2) * w0.w);
                    const float4 y1 = make_float4((buf[2 * j + 1].x * r2) * w1.x, (buf[2 * j + 1].y * r2) * w1.y,
                                                  (buf[2 * j + 1].z * r2) * w1.z, (buf[2 * j + 1].w * r2) * w1.w);
                    const __half2 h0 = __floats2half2_rn(y0.x, y0.y), h1 = __floats2half2_rn(y0.z, y0.w);
                    const __half2 h2 = __floats2half2_rn(y1.x, y1.y), h3 = __floats2half2_rn(y1.z, y1.w);
                    yh8[i8] = make_uint4(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1),
                                         __builtin_bit_cast(uint32_t, h2), __builtin_bit_cast(uint32_t, h3));
                }
            }
        } else if constexpr (OUT_MODE == 2) {
            float4 * yf4 = (float4 *) yv + ro4;
            gl_q8_1 * yqr = yq + (int64_t) tk * (n >> 5);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int i8 = tid + j * MBS;
                if (i8 < n8) {
                    const int i40 = 2 * i8, i41 = 2 * i8 + 1;
                    const float4 w0 = wn4[i40], w1 = wn4[i41];
                    const float4 y0 = make_float4((buf[2 * j].x * r2) * w0.x, (buf[2 * j].y * r2) * w0.y,
                                                  (buf[2 * j].z * r2) * w0.z, (buf[2 * j].w * r2) * w0.w);
                    const float4 y1 = make_float4((buf[2 * j + 1].x * r2) * w1.x, (buf[2 * j + 1].y * r2) * w1.y,
                                                  (buf[2 * j + 1].z * r2) * w1.z, (buf[2 * j + 1].w * r2) * w1.w);
                    yf4[i40] = y0; yf4[i41] = y1;
                    // 4 consecutive threads hold 4 * 8 = 32 elements = 1 q8_1 block
                    const int qb = i8 >> 2, c = tid & 3;
                    float amax = fmaxf(fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w))),
                                       fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
#pragma unroll
                    for (int o = 2; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 4));
                    const float d = amax / 127.0f;
                    const int8_t q0 = amax == 0.0f ? 0 : (int8_t) roundf(y0.x / d);
                    const int8_t q1 = amax == 0.0f ? 0 : (int8_t) roundf(y0.y / d);
                    const int8_t q2 = amax == 0.0f ? 0 : (int8_t) roundf(y0.z / d);
                    const int8_t q3 = amax == 0.0f ? 0 : (int8_t) roundf(y0.w / d);
                    const int8_t q4 = amax == 0.0f ? 0 : (int8_t) roundf(y1.x / d);
                    const int8_t q5 = amax == 0.0f ? 0 : (int8_t) roundf(y1.y / d);
                    const int8_t q6 = amax == 0.0f ? 0 : (int8_t) roundf(y1.z / d);
                    const int8_t q7 = amax == 0.0f ? 0 : (int8_t) roundf(y1.w / d);
                    int sum = (int) q0 + (int) q1 + (int) q2 + (int) q3 + (int) q4 + (int) q5 + (int) q6 + (int) q7;
#pragma unroll
                    for (int o = 2; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 4);
                    gl_q8_1 * bq = yqr + qb;
                    bq->qs[8 * c + 0] = q0; bq->qs[8 * c + 1] = q1; bq->qs[8 * c + 2] = q2; bq->qs[8 * c + 3] = q3;
                    bq->qs[8 * c + 4] = q4; bq->qs[8 * c + 5] = q5; bq->qs[8 * c + 6] = q6; bq->qs[8 * c + 7] = q7;
                    if (c == 0) bq->ds = make_half2(d, d * sum);
                }
            }
        }
        if (tk + 1 < r1_row) __syncthreads();
    }
}

template <int OUT_MODE>
__global__ void __launch_bounds__(MBS) k_gl_ts_mix_h(
        const float * __restrict__ xi, const __half * __restrict__ x_in,
        __half * __restrict__ mine, const __half * __restrict__ other,
        int * f_mine, const int * f_other, int seq, int * err, unsigned long long limit,
        const float * __restrict__ wp, float eps1, float * __restrict__ xo,
        const float * __restrict__ wn, float eps2, void * __restrict__ yv,
        gl_q8_1 * __restrict__ yq, int n, int nt, int ch) {
    __shared__ float sh[MBS / 64];
    const int sl = seq & 1;
    mine += sl * GTS_HALVES; other += sl * GTS_HALVES; f_mine += sl * (GTS_NB * GTS_FS); f_other += sl * (GTS_NB * GTS_FS);
    const int b = blockIdx.x, tid = threadIdx.x;
    const int r0 = b * ch, r1_row = min(nt, r0 + ch);
    const int n8 = n >> 3;
    const int64_t lo8 = (int64_t) r0 * n8, hi8 = (int64_t) r1_row * n8;
    for (int64_t i = lo8 + tid; i < hi8; i += MBS) ((uint4 *) mine)[i] = ((const uint4 *) x_in)[i];
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        *(volatile int *) (f_mine + b * GTS_FS) = seq;
        __threadfence_system();
        const volatile int * fo = f_other + b * GTS_FS;
        const unsigned long long t0 = wall_clock64();
        while (gl_ts_behind(*fo, seq)) {
            __builtin_amdgcn_s_sleep(2);
            if (wall_clock64() - t0 > limit) { *(volatile int *) err = seq; break; }
        }
    }
    __syncthreads();
    __threadfence_system();
    gl_ts_mix_h_rows<OUT_MODE>(xi, x_in, other, wp, eps1, xo, wn, eps2, yv, yq, n, r0, r1_row, sh);
}

// G9_GL_TS_OVERLAP (upstream #131 adapted to fused k_gl_ts_mix_h): splits each block's ch rows into np pieces (1..16)
// over pinned host RAM so D2H writes for piece p overlap with H2D reads + norm/residual compute for piece p - 1.
// Bit-identical to k_gl_ts_mix_h. Uses the second half of GlTsComm::flags (monotonic flags seq * 32 + p + 1).
template <int OUT_MODE>
__global__ void __launch_bounds__(MBS) k_gl_ts_mix_h_ovl(
        const float * __restrict__ xi, const __half * __restrict__ x_in,
        __half * __restrict__ mine, const __half * __restrict__ other,
        int * f_mine, const int * f_other, int seq, int * err, unsigned long long limit,
        const float * __restrict__ wp, float eps1, float * __restrict__ xo,
        const float * __restrict__ wn, float eps2, void * __restrict__ yv,
        gl_q8_1 * __restrict__ yq, int n, int nt, int ch, int np) {
    __shared__ float sh[MBS / 64];
    const int sl = seq & 1;
    mine += sl * GTS_HALVES; other += sl * GTS_HALVES; f_mine += sl * (GTS_NB * GTS_FS); f_other += sl * (GTS_NB * GTS_FS);
    const int b = blockIdx.x, tid = threadIdx.x;
    const int r0 = b * ch, r1_row = min(nt, r0 + ch);
    const int n8 = n >> 3;
    const int rp = (ch + np - 1) / np;
    const int fb = (int) ((uint32_t) seq * 32u);
    for (int p = 0; p <= np; ++p) {
        if (p < np) {
            const int wr0 = min(r1_row, r0 + p * rp), wr1 = min(r1_row, wr0 + rp);
            const int64_t lo8 = (int64_t) wr0 * n8, hi8 = (int64_t) wr1 * n8;
            for (int64_t i = lo8 + tid; i < hi8; i += MBS) ((uint4 *) mine)[i] = ((const uint4 *) x_in)[i];
            __threadfence_system();
            __syncthreads();
            if (tid == 0) {
                *(volatile int *) (f_mine + b * GTS_FS) = fb + p + 1;
                __threadfence_system();
            }
        }
        if (p > 0) {
            const int pr0 = min(r1_row, r0 + (p - 1) * rp), pr1 = min(r1_row, pr0 + rp);
            if (pr0 < pr1) {
                gl_ts_mix_h_rows<OUT_MODE>(xi, x_in, other, wp, eps1, xo, wn, eps2, yv, yq, n, pr0, pr1, sh);
            }
            __syncthreads();
        }
        if (p < np) {
            if (tid == 0) {
                const volatile int * fo = f_other + b * GTS_FS;
                const unsigned long long t0 = wall_clock64();
                while (gl_ts_behind(*fo, fb + p + 1)) {
                    __builtin_amdgcn_s_sleep(2);
                    if (wall_clock64() - t0 > limit) { *(volatile int *) err = seq; break; }
                }
            }
            __syncthreads();
            __threadfence_system();
        }
    }
}

// the pinned buffers: per rank 2 slots (a rank is at most one sum ahead of its peer: the next sum waits for the peer's
// flags of this one) and their flags. Slot = seq & 1.
struct GlTsComm {
    int dev[2] = {0, 1};
    float * buf[2] = {};      // host: 2 slots of GTS_FLOATS a rank
    int * flags = nullptr;    // [rank][slot][GTS_NB] x GTS_FS, twice: second set is k_gl_ts_mix_h_ovl's
    int * err = nullptr;
    float * dbuf[2][2] = {};  // device pointers: [card of rank r][buffer of rank q]
    int * dfl[2][2] = {};     // [card of rank r][flags of rank q]
    int * derr[2] = {};
    unsigned long long limit[2] = {};
    uint32_t seq[2] = {0, 0};
    int ovl = 0;              // G9_GL_TS_OVERLAP: pieces per block in sum_mix_h over host RAM (0: off)
    // a decode graph is being launched or recorded on rank r: its sums' numbers as offsets from q0[r], the count at the pass's start
    bool rel[2] = {false, false};
    uint32_t q0[2] = {0, 0};
    DInt dseq(int r, uint32_t q) const { return rel[r] ? DInt::rel((int) (q - q0[r])) : DInt((int) q); }
    bool p2p[2] = {};           // rank q's slots and flags are in card q^1's VRAM (p2p_mem[q])
    void * p2p_mem[2] = {};
    static constexpr size_t FLAG_INTS = (size_t) 2 * 2 * GTS_NB * GTS_FS;

    GlTsComm(int a, int b) {
        dev[0] = a; dev[1] = b;
        const unsigned fl = hipHostMallocCoherent | hipHostMallocPortable | hipHostMallocMapped;
        for (int r = 0; r < 2; ++r) G9_CK(hipHostMalloc((void **) &buf[r], 2 * GTS_FLOATS * 4, fl));
        G9_CK(hipHostMalloc((void **) &flags, 2 * FLAG_INTS * 4, fl));
        G9_CK(hipHostMalloc((void **) &err, 64, fl));
        memset(flags, 0, 2 * FLAG_INTS * 4);
        *err = 0;
        int prev = 0;
        G9_CK(hipGetDevice(&prev));
        for (int r = 0; r < 2; ++r) {
            G9_CK(hipSetDevice(dev[r]));
            int * df = nullptr;
            for (int q = 0; q < 2; ++q) G9_CK(hipHostGetDevicePointer((void **) &dbuf[r][q], buf[q], 0));
            G9_CK(hipHostGetDevicePointer((void **) &df, flags, 0));
            for (int q = 0; q < 2; ++q) dfl[r][q] = df + (size_t) q * 2 * GTS_NB * GTS_FS;
            G9_CK(hipHostGetDevicePointer((void **) &derr[r], err, 0));
            int khz = 0;
            G9_CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev[r]));
            limit[r] = (unsigned long long) (khz > 0 ? khz : 100000) * 1000ull * 30ull;   // 30 s
        }
        p2p_init();
        if (dev[0] != dev[1] && ts_probe_enabled()) {
            for (int q = 0; q < 2; ++q) {
                if (p2p[q]) continue;
                const LinkProbeResult pr = probe_gpu_link(dev[q], dev[q ^ 1], dbuf[q][q], dbuf[q ^ 1][q], 2 * GTS_FLOATS * 4);
                if (!pr.ok) {
                    const int dw = dev[q], dr = dev[q ^ 1];
                    release();
                    (void) hipSetDevice(prev);
                    throw std::runtime_error(ts_host_probe_error(dw, dr, pr.detail));
                }
            }
        }
        G9_CK(hipSetDevice(prev));
        ovl = std::max(0, std::min(16, env_int("G9_GL_TS_OVERLAP", 0)));
        if (ovl && (p2p[0] || p2p[1])) {
            fprintf(stderr, "g9: glimmer G9_GL_TS_OVERLAP=%d: off (sums go over P2P)\n", ovl);
            ovl = 0;
        }
        if (ovl) fprintf(stderr, "g9: glimmer G9_GL_TS_OVERLAP=%d: prefill sums overlap both directions over host RAM\n", ovl);
    }
    void p2p_init() {
        const char * e = getenv("G9_RS_P2P");
        const int want = e && *e ? atoi(e) : 2;
        if (want <= 0 || dev[0] == dev[1]) return;
        int can[2] = {0, 0};   // can[r]: rank r's card reaches the other card's VRAM
        for (int r = 0; r < 2; ++r)
            if (hipDeviceCanAccessPeer(&can[r], dev[r], dev[r ^ 1]) != hipSuccess) { (void) hipGetLastError(); can[r] = 0; }
        bool mv[2] = {false, false};   // rank q's buffers move into card q^1's VRAM (q's card writes them over P2P)
        if (want >= 2 && can[0] && can[1]) mv[0] = mv[1] = true;
        else if (can[1]) mv[1] = true;
        else if (can[0]) mv[0] = true;
        const size_t nb = 2 * GTS_FLOATS * 4, nf = (size_t) 2 * GTS_NB * GTS_FS * 4;   // a rank's 2 slots, its 2 slots' flags
        for (int q = 0; q < 2; ++q) {
            if (!mv[q]) continue;
            const int w = dev[q], h = dev[q ^ 1];   // writer's card, holder's (reader's)
            G9_CK(hipSetDevice(w));
            const hipError_t pe = hipDeviceEnablePeerAccess(h, 0);
            (void) hipGetLastError();
            if (pe != hipSuccess && pe != hipErrorPeerAccessAlreadyEnabled) {
                fprintf(stderr, "g9: glimmer G9_RS_P2P: card %d refused peer access to card %d (%s): rank %d's sums through host memory\n", w, h,
                        hipGetErrorString(pe), q);
                continue;
            }
            G9_CK(hipSetDevice(h));
            void * p = nullptr;
            const char * kind = "uncached";
#ifdef hipDeviceMallocUncached
            if (hipExtMallocWithFlags(&p, nb + nf, hipDeviceMallocUncached) != hipSuccess) { (void) hipGetLastError(); p = nullptr; }
#endif
            if (!p) {
                kind = "fine-grained";
                if (hipExtMallocWithFlags(&p, nb + nf, hipDeviceMallocFinegrained) != hipSuccess) {
                    (void) hipGetLastError();
                    fprintf(stderr, "g9: glimmer G9_RS_P2P: no uncached / fine-grained memory on card %d: rank %d's sums through host memory\n", h, q);
                    continue;
                }
            }
            G9_CK(hipMemset(p, 0, nb + nf));   // flags start at 0, as the host ones
            G9_CK(hipDeviceSynchronize());
            if (w != h && ts_probe_enabled()) {
                const LinkProbeResult pr = probe_gpu_link(w, h, p, p, nb + nf);
                if (!pr.ok) {
                    fprintf(stderr, "g9: glimmer G9_RS_P2P: startup probe failed for rank %d (card %d -> card %d, %s): %s — falling back to host memory\n",
                            q, w, h, kind, pr.detail.c_str());
                    (void) hipSetDevice(h);
                    (void) hipFree(p);
                    continue;
                }
            }
            p2p_mem[q] = p; p2p[q] = true;
            for (int r = 0; r < 2; ++r) {   // the same address on both cards (the writer maps the holder's memory at its addresses)
                dbuf[r][q] = (float *) p;
                dfl[r][q] = (int *) ((char *) p + nb);
            }
            fprintf(stderr, "g9: glimmer G9_RS_P2P: rank %d (card %d) writes its sums into card %d's VRAM (%s, %.1f MiB)\n", q, w, h, kind,
                    (nb + nf) / 1048576.0);
        }
        if (e || p2p[0] || p2p[1])
            fprintf(stderr, "g9: glimmer G9_RS_P2P=%d: %s (can-access-peer %d->%d %d, %d->%d %d)\n", want,
                    p2p[0] && p2p[1] ? "symmetric" : p2p[0] || p2p[1] ? "one way" : "host memory", dev[0], dev[1], can[0], dev[1], dev[0], can[1]);
    }
    void release() {
        int prev = 0;
        (void) hipGetDevice(&prev);
        for (int q = 0; q < 2; ++q)
            if (p2p_mem[q]) { (void) hipSetDevice(dev[q ^ 1]); (void) hipFree(p2p_mem[q]); p2p_mem[q] = nullptr; }
        (void) hipSetDevice(prev);   // the Glimmer destructor goes on with rank 0's card
        for (int r = 0; r < 2; ++r) if (buf[r]) { (void) hipHostFree(buf[r]); buf[r] = nullptr; }
        if (flags) { (void) hipHostFree(flags); flags = nullptr; }
        if (err) { (void) hipHostFree(err); err = nullptr; }
    }
    ~GlTsComm() { release(); }
    // rank r's partial x[0, n) plus the other rank's, in place, on stream s of rank r's card
    void sum(int r, float * x, size_t n, hipStream_t s) {
        for (size_t o = 0; o < n; o += GTS_FLOATS) {
            const int m = (int) std::min(GTS_FLOATS, n - o);
            const uint32_t q = ++seq[r];
            const int cap = m <= 16384 ? 8 : GTS_NB;
            const int nb = std::max(1, std::min(cap, (m + 1023) / 1024));
            k_gl_ts_sum<<<nb, 256, 0, s>>>(x + o, dbuf[r][r], dbuf[r][r ^ 1], m, dfl[r][r], dfl[r][r ^ 1], dseq(r, q), derr[r], limit[r]);
        }
    }
    // fp16 transfer (half the PCIe bytes) -> fp32 sum in out[0, n) (x_in must not alias out)
    void sum_h(int r, const __half * x_in, float * out, size_t n, hipStream_t s) {
        for (size_t o = 0; o < n; o += GTS_HALVES) {
            const int m = (int) std::min(GTS_HALVES, n - o);
            const uint32_t q = ++seq[r];
            const int nb = std::max(1, std::min(GTS_NB, (m + 2047) / 2048));
            k_gl_ts_sum_h<<<nb, 256, 0, s>>>(x_in + o, out + o, (__half *) dbuf[r][r], (const __half *) dbuf[r][r ^ 1], m,
                                             dfl[r][r], dfl[r][r ^ 1], (int) q, derr[r], limit[r]);
        }
    }
    // reserve the next P2P slot on rank r (used by fused DFlash-2 P2P+conv kernels)
    GlTsSlot next_slot(int r) {
        const uint32_t q = ++seq[r];
        const int sl = (int) (q & 1u);
        GlTsSlot s{};
        s.mine = (__half *) dbuf[r][r] + (size_t) sl * GTS_HALVES;
        s.other = (const __half *) dbuf[r][r ^ 1] + (size_t) sl * GTS_HALVES;
        s.f_mine = dfl[r][r] + (size_t) sl * (GTS_NB * GTS_FS);
        s.f_other = dfl[r][r ^ 1] + (size_t) sl * (GTS_NB * GTS_FS);
        s.err = derr[r];
        s.limit = limit[r];
        s.seq = (int) q;
        return s;
    }
    // fused all-reduce + mix_row4 (returns true if fused, false to fall back to sum + launch_mix)
    template <int OUT_MODE>
    bool sum_mix(int r, int nt, int E, const float * xi, const float * t_in, const float * wp, float eps1,
                 float * xo, const float * wn, float eps2, void * yv, gl_q8_1 * yq, uint32_t * ylg, int ntl, hipStream_t s) {
        if (nt > GTS_NB || (E & 31) != 0 || E > MBS * 16 || (size_t) nt * E > GTS_FLOATS) return false;
        static const bool p2p_f16 = getenv("G9_GL_TS_F16") && atoi(getenv("G9_GL_TS_F16")) != 0;
        const uint32_t q = ++seq[r];
        if (p2p_f16)
            k_gl_ts_mix_row4<OUT_MODE, true><<<nt, MBS, 0, s>>>(xi, t_in, dbuf[r][r], dbuf[r][r ^ 1],
                dfl[r][r], dfl[r][r ^ 1], dseq(r, q), derr[r], limit[r],
                wp, eps1, xo, wn, eps2, yv, yq, ylg, E, nt, ntl);
        else
            k_gl_ts_mix_row4<OUT_MODE, false><<<nt, MBS, 0, s>>>(xi, t_in, dbuf[r][r], dbuf[r][r ^ 1],
                dfl[r][r], dfl[r][r ^ 1], dseq(r, q), derr[r], limit[r],
                wp, eps1, xo, wn, eps2, yv, yq, ylg, E, nt, ntl);
        return true;
    }
    // fused fp16 all-reduce + mix_row4 (returns true if fused, false to fall back to sum_h + launch_mix)
    template <int OUT_MODE>
    bool sum_mix_h(int r, int nt, int E, const float * xi, const __half * x_in, const float * wp, float eps1,
                   float * xo, const float * wn, float eps2, void * yv, gl_q8_1 * yq, hipStream_t s) {
        if ((E & 31) != 0 || E > MBS * 16 || (size_t) nt * E > GTS_HALVES) return false;
        const uint32_t q = ++seq[r];
        const int ch = (nt + GTS_NB - 1) / GTS_NB;
        const int nb = (nt + ch - 1) / ch;
        if (ovl > 0 && ch >= 2) {
            const int np = std::min(ovl, ch);
            k_gl_ts_mix_h_ovl<OUT_MODE><<<nb, MBS, 0, s>>>(xi, x_in, (__half *) dbuf[r][r], (const __half *) dbuf[r][r ^ 1],
                dfl[r][r] + FLAG_INTS, dfl[r][r ^ 1] + FLAG_INTS, (int) q, derr[r], limit[r],
                wp, eps1, xo, wn, eps2, yv, yq, E, nt, ch, np);
        } else {
            k_gl_ts_mix_h<OUT_MODE><<<nb, MBS, 0, s>>>(xi, x_in, (__half *) dbuf[r][r], (const __half *) dbuf[r][r ^ 1],
                dfl[r][r], dfl[r][r ^ 1], (int) q, derr[r], limit[r],
                wp, eps1, xo, wn, eps2, yv, yq, E, nt, ch);
        }
        return true;
    }
    void check() const {
        if (*(volatile int *) err) {
            fprintf(stderr, "g9: glimmer tensor split: an all-reduce waited 30 s for the other card (sum %d): the two ranks diverged\n", *err);
            abort();
        }
    }
};

// rank 1's host thread: one job at a time
class GlTsWorker {
public:
    explicit GlTsWorker(int dev) : th_([this, dev] { loop(dev); }) {}
    ~GlTsWorker() {
        { std::lock_guard<std::mutex> l(m_); quit_ = true; posted_.fetch_add(1); }
        cv_.notify_one();
        th_.join();
    }
    void post(std::function<void()> f) {
        { std::lock_guard<std::mutex> l(m_); job_ = std::move(f); posted_.fetch_add(1); }
        cv_.notify_one();
    }
    // waits for the posted job; returns what it threw (null: nothing)
    std::exception_ptr wait() {
        while (done_.load(std::memory_order_acquire) != posted_.load()) std::this_thread::yield();
        std::exception_ptr e = ex_;
        ex_ = nullptr;
        return e;
    }
private:
    void loop(int dev) {
        G9_CK(hipSetDevice(dev));
        uint64_t seen = 0;
        for (;;) {
            const auto t0 = std::chrono::steady_clock::now();   // spin a little (decode posts every few ms), then sleep
            while (posted_.load() == seen && std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(2))
                std::this_thread::yield();
            std::function<void()> f;
            {
                std::unique_lock<std::mutex> l(m_);
                cv_.wait(l, [&] { return posted_.load() != seen; });
                seen = posted_.load();
                if (quit_) return;
                f = std::move(job_);
            }
            try { f(); } catch (...) { ex_ = std::current_exception(); }
            done_.store(seen, std::memory_order_release);
        }
    }
    std::mutex m_;
    std::condition_variable cv_;
    std::function<void()> job_;
    std::atomic<uint64_t> posted_{0}, done_{0};
    std::exception_ptr ex_;
    bool quit_ = false;
    std::thread th_;   // last: starts after the members above exist
};

// the all-reduces of more than two ranks. A rank's count goes up by one a sum, on every rank alike
struct GlTsCommN {
    CommN c;
    size_t cap;   // floats a call at most
    struct alignas(64) Rank {
        uint32_t seq = 0;
        // a decode graph is being launched or recorded: its sums take their numbers as offsets from q0, the count at the pass's start,
        // which the card reads at d_seq (Glimmer::dseq_)
        uint32_t q0 = 0;
        bool rel = false;
        const int * d_seq = nullptr;
    } r[G9_MAX_CARDS];
    GlTsCommN(const std::vector<int> & devs, size_t max_floats) : c(devs, max_floats), cap(max_floats) {}
    // f(offset, elements, number, d_seq) for each call a sum of n elements takes
    template <class F> void calls(int k, size_t n, F f) {
        Rank & q = r[k];
        for (size_t o = 0; o < n; o += cap) {
            const uint32_t s = ++q.seq;
            f(o, (int) std::min(cap, n - o), q.rel ? s - q.q0 : s, q.rel ? q.d_seq : nullptr);
        }
    }
    void sum(int k, float * x, size_t n, hipStream_t st) {
        calls(k, n, [&](size_t o, int m, uint32_t s, const int * d) { c.allreduce_f32(k, st, x + o, m, s, d); });
    }
    void sum_h(int k, const __half * x_in, float * out, size_t n, hipStream_t st) {
        calls(k, n, [&](size_t o, int m, uint32_t s, const int * d) { c.allreduce_f16(k, st, x_in + o, out + o, m, s, d); });
    }
    void check() const {
        if (const int e = c.check_err()) {
            fprintf(stderr, "g9: glimmer tensor split: an all-reduce timed out waiting for another card (sum %d): the ranks diverged\n", e);
            abort();
        }
    }
};

// what rank 0 owns. Destroyed cleanly: stop the workers, drain & destroy each peer on its card, drain card 0, then free the comm
struct GlTsGroup {
    const std::vector<int> devs;                          // rank by rank
    std::unique_ptr<GlTsComm> comm;                       // two ranks
    std::unique_ptr<GlTsCommN> commn;                     // more
    std::vector<std::unique_ptr<Glimmer>> peers;          // [rank - 1]
    std::vector<std::unique_ptr<GlTsWorker>> workers;     // [rank - 1]
    bool inside = false;   // a fanned-out call is running: its inner calls (prefill -> pass ..) stay local
    GlTsGroup(const std::vector<int> & d, size_t max_floats) : devs(d), peers(d.size() - 1) {
        if (d.size() == 2) comm = std::make_unique<GlTsComm>(d[0], d[1]);
        else commn = std::make_unique<GlTsCommN>(d, max_floats);
    }
    ~GlTsGroup() {
        workers.clear();
        int prev = -1;
        (void) hipGetDevice(&prev);
        for (size_t k = 0; k < peers.size(); ++k) {
            (void) hipSetDevice(devs[k + 1]);
            (void) hipDeviceSynchronize();
            peers[k].reset();
        }
        (void) hipSetDevice(devs[0]);
        (void) hipDeviceSynchronize();
        if (prev >= 0 && prev != devs[0]) (void) hipSetDevice(prev);
    }
    void check() const { if (comm) comm->check(); else commn->check(); }
    // waits for every worker; the first exception by rank (null: none) and its rank
    std::exception_ptr wait(int * rank = nullptr) {
        std::exception_ptr e;
        for (size_t k = 0; k < workers.size(); ++k)
            if (std::exception_ptr x = workers[k]->wait(); x && !e) { e = x; if (rank) *rank = (int) k + 1; }
        return e;
    }
};

// at the end of a call that ran on the workers too: waits for them. A rank past 0 that failed alone has left the ranks different
struct GlTsJoin {
    GlTsGroup & g;
    const char * what;
    bool run = false;   // of ts_run
    int uncaught = std::uncaught_exceptions();
    ~GlTsJoin() {
        int k = 0;
        std::exception_ptr e = g.wait(&k);
        if (run) g.inside = false;
        if (e && std::uncaught_exceptions() == uncaught) {
            try { std::rethrow_exception(e); } catch (const std::exception & x) { fprintf(stderr, "g9: glimmer %s: card %d: %s\n", what, k + 1, x.what()); }
            abort();
        }
        g.check();
    }
};

// rank's part [off, off + n) of the FFN width: whole super-blocks of 256, the last ranks one more where they do not divide (19968 over
// four: 19, 19, 20, 20 blocks. The home card has the drafter, the taps and the vision tower to hold too)
struct GlFfCut { int off, n; };
static GlFfCut gl_ff_cut(int n_ff, int rank, int n_ranks) {
    const int b = n_ff / 256, q = b / n_ranks, big = n_ranks - b % n_ranks;   // ranks from `big` on: q + 1
    return {(rank * q + std::max(0, rank - big)) * 256, (q + (rank >= big ? 1 : 0)) * 256};
}
// an even cut is Weights::load's (glimmer_ts_slice); two cards take no other
static bool gl_ff_even(int n_ff, int n_ranks) { return n_ranks < 3 || n_ff % (256 * n_ranks) == 0; }
static bool gl_is_ffn(const std::string & name) {
    for (const char * s : {".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight"}) {
        const size_t n = strlen(s);
        if (name.size() > n && !name.compare(name.size() - n, n, s)) return true;
    }
    return false;
}
// a rank's config
static GlimmerConfig gl_rank_config(const GlimmerConfig & c0, int rank, int n_ranks) {
    if (gl_ff_even(c0.n_ff, n_ranks)) return glimmer_ts_config(c0, n_ranks);
    if (c0.n_ff / 256 < n_ranks) throw std::runtime_error("tensor split: feed-forward width " + std::to_string(c0.n_ff) + " over " + std::to_string(n_ranks) + " cards");
    GlimmerConfig c = c0;
    c.n_ff = 256 * n_ranks;   // the heads as any split's
    c = glimmer_ts_config(c, n_ranks);
    c.n_ff = gl_ff_cut(c0.n_ff, rank, n_ranks).n;
    return c;
}
