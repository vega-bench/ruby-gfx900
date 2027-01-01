// The tensor split over n = 2 .. G9_MAX_CARDS cards (G9_TSPLIT=a,b[,..]), included by qwen35.hip (inside namespace g9).
//
// n Qwen35 instances ("ranks"), one a card, each a narrower copy of the model: 1 / n of the attention heads, of the GDN heads and of
// every FFN / expert hidden width (llama.cpp -sm tensor's cut; tsplit_cut.h). Fewer KV heads than ranks: neighbouring ranks hold a
// copy of one. Norms, hc mixers, PLE, the router and the QSA indexer are mirrored. Only each block's output (t_, nt x n_embd floats)
// is partial: ts_sum adds the ranks' parts after every token mixer and every FFN. Rank 0 is the object the tools hold; it runs every
// call on the caller's thread while a worker thread a rank runs the same call on the others.
//
// Two ranks: the all-reduce below goes through pinned host memory or P2P (rs_p2p.inc). One kernel a rank writes its half, raises a flag,
// spins for the peer's flag, adds. Both ranks add the same two fp32 numbers, so their results are bit-identical and the mirrored state
// cannot drift. More ranks: CommN (comm_n.h), whose sums are the same bits on every rank too.

constexpr int TS_NB = 8;                        // blocks of the all-reduce kernel (each with its own flag)
constexpr int TS_FS = 16;                       // ints between flags (a cache line)
constexpr size_t TS_FLOATS = (size_t) 1 << 18;  // floats a launch (1 MiB); longer sums take several

__global__ void __launch_bounds__(256) k_ts_sum(float * __restrict__ x, float * __restrict__ mine, const float * __restrict__ other,
        int n, int * f_mine, const int * f_other, QInt<&Q4Step::seq> sq, int * err, unsigned long long limit) {
    const CodePf<10> cpf_(threadIdx.x, blockIdx.x == 0);
    const int seq = sq.get();
    const int sl = seq & 1;
    mine += sl * TS_FLOATS; other += sl * TS_FLOATS; f_mine += sl * (TS_NB * TS_FS); f_other += sl * (TS_NB * TS_FS);
    const int gt = blockIdx.x * 256 + threadIdx.x, gn = gridDim.x * 256, n4 = n / 4;
    for (int i = gt; i < n4; i += gn) ((float4 *) mine)[i] = ((const float4 *) x)[i];
    if (gt < n - 4 * n4) mine[4 * n4 + gt] = x[4 * n4 + gt];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile int *) (f_mine + blockIdx.x * TS_FS) = seq;
        __threadfence_system();
        const volatile int * fo = f_other + blockIdx.x * TS_FS;
        if (!ts_failed()) {
            const unsigned long long t0 = wall_clock64();
            for (unsigned p = 0; *fo - seq < 0; ++p) {
                __builtin_amdgcn_s_sleep(2);
                if ((p & 63u) == 63u && ts_failed()) break;
                if (limit && wall_clock64() - t0 > limit) { ts_trip_seq(err, seq); break; }   // never hang the card
            }
        }
    }
    __syncthreads();
    __threadfence_system();
    for (int i = gt; i < n4; i += gn) {
        const float4 a = ((const float4 *) x)[i], b = ((const float4 *) other)[i];
        ((float4 *) x)[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
    if (gt < n - 4 * n4) x[4 * n4 + gt] += other[4 * n4 + gt];
}

// k_ts_sum where each card keeps only its own columns: ns floats at xs (this card's partial of the other card's columns) go out, the other
// card's partial of this card's nr floats is added to xr. The same float sums as k_ts_sum's, half of its bytes (G9_HC_OWN). ns, nr: multiples of 4
__global__ void __launch_bounds__(256) k_ts_sum_own(const float * __restrict__ xs, int ns, float * __restrict__ xr, int nr, float * __restrict__ mine,
        const float * __restrict__ other, int * f_mine, const int * f_other, QInt<&Q4Step::seq> sq, int * err, unsigned long long limit) {
    const CodePf<10> cpf_(threadIdx.x, blockIdx.x == 0);
    const int seq = sq.get();
    const int sl = seq & 1;
    mine += sl * TS_FLOATS; other += sl * TS_FLOATS; f_mine += sl * (TS_NB * TS_FS); f_other += sl * (TS_NB * TS_FS);
    const int gt = blockIdx.x * 256 + threadIdx.x, gn = gridDim.x * 256;
    for (int i = gt; i < ns / 4; i += gn) ((float4 *) mine)[i] = ((const float4 *) xs)[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile int *) (f_mine + blockIdx.x * TS_FS) = seq;
        __threadfence_system();
        const volatile int * fo = f_other + blockIdx.x * TS_FS;
        if (!ts_failed()) {
            const unsigned long long t0 = wall_clock64();
            for (unsigned p = 0; *fo - seq < 0; ++p) {
                __builtin_amdgcn_s_sleep(2);
                if ((p & 63u) == 63u && ts_failed()) break;
                if (limit && wall_clock64() - t0 > limit) { ts_trip_seq(err, seq); break; }   // never hang the card
            }
        }
    }
    __syncthreads();
    __threadfence_system();
    for (int i = gt; i < nr / 4; i += gn) {
        const float4 a = ((const float4 *) xr)[i], b = ((const float4 *) other)[i];
        ((float4 *) xr)[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}

// a long sum (a prefill chunk's outputs), writes and reads at the same time: k_ts_sum's blocks all write, then all read, which uses
// one PCIe direction at a time. Here a block's waves 0 and 1 copy 4 KiB pieces of x out, each with its own flag, while waves 2
// and 3 add the other card's pieces as their flags arrive (and once this card's wave has copied the piece: `done`).
static __device__ __forceinline__ float ts_hf(uint32_t h) { __half_raw r; r.x = (uint16_t) h; return __half2float(__half(r)); }
static __device__ __forceinline__ float ts_r(float a) { return __half2float(__float2half(a)); }
static __device__ __forceinline__ uint32_t ts_h2(float a, float b) { return __builtin_bit_cast(uint32_t, __floats2half2_rn(a, b)); }
constexpr int TSL_PC = 1024;                     // floats a piece
constexpr size_t TSL_FLOATS = (size_t) 1 << 21;  // floats a launch (8 MiB)
constexpr size_t TSL_FLAGS = TSL_FLOATS / TSL_PC * TS_FS;   // ints of a slot's flags
// H: the pieces cross as fp16 (half the bytes) and both cards add the rounded halves, so they still hold the same sum; exact when x is
// fp16 widened (a prefill GEMM's output).
template <bool H> __global__ void __launch_bounds__(256) k_ts_suml(float * __restrict__ x, float * __restrict__ mine, const float * __restrict__ other,
        int np, int * f_mine, const int * f_other, QInt<&Q4Step::seq3> sq, int * err, unsigned long long limit) {
    const int seq = sq.get();
    const int sl = seq & 1;
    mine += sl * TSL_FLOATS; other += sl * TSL_FLOATS; f_mine += sl * TSL_FLAGS; f_other += sl * TSL_FLAGS;
    __shared__ int done_[2];
    volatile int * done = done_;
    const int w = threadIdx.x >> 6, lane = threadIdx.x & 63, pr = w & 1, P = gridDim.x * 2;
    if (threadIdx.x < 2) done[threadIdx.x] = 0;
    __syncthreads();
    int k = 0;
    for (int b = blockIdx.x * 2 + pr; b < np; b += P) {
        ++k;
        float4 * xb = (float4 *) (x + (size_t) b * TSL_PC) + lane;
        float4 v[4];
        if (w < 2) {
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = xb[i * 64];
            if constexpr (H) {
                uint4 * o = (uint4 *) (mine + (size_t) b * (TSL_PC / 2)) + lane;
#pragma unroll
                for (int i = 0; i < 2; ++i) o[i * 64] = make_uint4(ts_h2(v[2 * i].x, v[2 * i].y), ts_h2(v[2 * i].z, v[2 * i].w),
                                                                   ts_h2(v[2 * i + 1].x, v[2 * i + 1].y), ts_h2(v[2 * i + 1].z, v[2 * i + 1].w));
            } else {
                float4 * o = (float4 *) (mine + (size_t) b * TSL_PC) + lane;
#pragma unroll
                for (int i = 0; i < 4; ++i) o[i * 64] = v[i];
            }
            __threadfence_system();
            if (lane == 0) { *(volatile int *) (f_mine + (size_t) b * TS_FS) = seq; done[pr] = k; }
        } else {
            if (lane == 0) {
                const volatile int * fo = f_other + (size_t) b * TS_FS;
                if (!ts_failed()) {
                    const unsigned long long t0 = wall_clock64();
                    for (unsigned p = 0; done[pr] < k || *fo - seq < 0; ++p) {
                        __builtin_amdgcn_s_sleep(1);
                        if ((p & 63u) == 63u && ts_failed()) break;
                        if (limit && wall_clock64() - t0 > limit) { ts_trip_seq(err, seq); break; }   // never hang the card
                    }
                }
            }
            __threadfence_system();
            if constexpr (H) {
                const uint4 * o = (const uint4 *) (other + (size_t) b * (TSL_PC / 2)) + lane;
                uint4 u[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) u[i] = o[i * 64];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    v[2 * i] = make_float4(ts_hf(u[i].x), ts_hf(u[i].x >> 16), ts_hf(u[i].y), ts_hf(u[i].y >> 16));
                    v[2 * i + 1] = make_float4(ts_hf(u[i].z), ts_hf(u[i].z >> 16), ts_hf(u[i].w), ts_hf(u[i].w >> 16));
                }
            } else {
                const float4 * o = (const float4 *) (other + (size_t) b * TSL_PC) + lane;
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = o[i * 64];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 a = xb[i * 64];
                if constexpr (H) a = make_float4(ts_r(a.x), ts_r(a.y), ts_r(a.z), ts_r(a.w));
                xb[i * 64] = make_float4(a.x + v[i].x, a.y + v[i].y, a.z + v[i].z, a.w + v[i].w);
            }
        }
    }
}

// k_ts_suml between two ranges that do not overlap: this card's np pieces of src go out while the other card's nq pieces come in to dst
// (ADD: added to it). H: as fp16; without ADD the sender then keeps the rounded values too, the same rows on both cards
template <bool H, bool ADD> __global__ void __launch_bounds__(256) k_ts_xch(float * __restrict__ src, int np, float * __restrict__ dst, int nq,
        float * __restrict__ mine, const float * __restrict__ other, int * f_mine, const int * f_other, QInt<&Q4Step::seq3> sq, int * err, unsigned long long limit) {
    const int seq = sq.get();
    const int sl = seq & 1;
    mine += sl * TSL_FLOATS; other += sl * TSL_FLOATS; f_mine += sl * TSL_FLAGS; f_other += sl * TSL_FLAGS;
    const int w = threadIdx.x >> 6, lane = threadIdx.x & 63, P = gridDim.x * 2;
    const int n = w < 2 ? np : nq;
    for (int b = blockIdx.x * 2 + (w & 1); b < n; b += P) {
        float4 * xb = (float4 *) ((w < 2 ? src : dst) + (size_t) b * TSL_PC) + lane;
        float4 v[4];
        if (w < 2) {
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = xb[i * 64];
            if constexpr (H) {
                uint4 * o = (uint4 *) (mine + (size_t) b * (TSL_PC / 2)) + lane;
#pragma unroll
                for (int i = 0; i < 2; ++i) o[i * 64] = make_uint4(ts_h2(v[2 * i].x, v[2 * i].y), ts_h2(v[2 * i].z, v[2 * i].w),
                                                                   ts_h2(v[2 * i + 1].x, v[2 * i + 1].y), ts_h2(v[2 * i + 1].z, v[2 * i + 1].w));
                if constexpr (!ADD)
#pragma unroll
                    for (int i = 0; i < 4; ++i) xb[i * 64] = make_float4(ts_r(v[i].x), ts_r(v[i].y), ts_r(v[i].z), ts_r(v[i].w));
            } else {
                float4 * o = (float4 *) (mine + (size_t) b * TSL_PC) + lane;
#pragma unroll
                for (int i = 0; i < 4; ++i) o[i * 64] = v[i];
            }
            __threadfence_system();
            if (lane == 0) *(volatile int *) (f_mine + (size_t) b * TS_FS) = seq;
        } else {
            if (lane == 0) {
                const volatile int * fo = f_other + (size_t) b * TS_FS;
                if (!ts_failed()) {
                    const unsigned long long t0 = wall_clock64();
                    for (unsigned p = 0; *fo - seq < 0; ++p) {
                        __builtin_amdgcn_s_sleep(1);
                        if ((p & 63u) == 63u && ts_failed()) break;
                        if (limit && wall_clock64() - t0 > limit) { ts_trip_seq(err, seq); break; }
                    }
                }
            }
            __threadfence_system();
            if constexpr (H) {
                const uint4 * o = (const uint4 *) (other + (size_t) b * (TSL_PC / 2)) + lane;
                uint4 u[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) u[i] = o[i * 64];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    v[2 * i] = make_float4(ts_hf(u[i].x), ts_hf(u[i].x >> 16), ts_hf(u[i].y), ts_hf(u[i].y >> 16));
                    v[2 * i + 1] = make_float4(ts_hf(u[i].z), ts_hf(u[i].z >> 16), ts_hf(u[i].w), ts_hf(u[i].w >> 16));
                }
            } else {
                const float4 * o = (const float4 *) (other + (size_t) b * TSL_PC) + lane;
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = o[i * 64];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if constexpr (ADD) { const float4 a = xb[i * 64]; v[i] = make_float4(a.x + v[i].x, a.y + v[i].y, a.z + v[i].z, a.w + v[i].w); }
                xb[i * 64] = v[i];
            }
        }
    }
}

// Sharded output.weight gather (G9_TS_LM=1, 2 ranks): rank 1 writes its contiguous [nt][v_loc] slice into mine (dbuf[1][1],
// P2P VRAM on card 0 or pinned coherent host memory) and raises f_mine; rank 0 waits for f_other, scatters into
// dst[col][dst_col_off + ..] (stride dst_stride), and raises f_mine back so rank 1 never overwrites a live slot on reuse.
// 100% HIP-graph safe: uses QInt<&Q4Step::seq> and TsComm's fixed dbuf/dfl pointers (exact same protocol as k_ts_sum).
__global__ void __launch_bounds__(256) k_ts_lm_gather(
        int rank, float * __restrict__ dst, int64_t dst_stride, int64_t dst_col_off,
        const float * __restrict__ src, int64_t v_loc, int64_t elem0, int m,
        float * __restrict__ mine, const float * __restrict__ other,
        int * f_mine, const int * f_other, QInt<&Q4Step::seq> sq, int * err, unsigned long long limit) {
    const int seq = sq.get();
    const int sl = seq & 1;
    mine += sl * TS_FLOATS; other += sl * TS_FLOATS;
    f_mine += sl * (TS_NB * TS_FS); f_other += sl * (TS_NB * TS_FS);
    const int m4 = m >> 2, ch = (m4 + (int) gridDim.x - 1) / (int) gridDim.x;
    const int lo = (int) blockIdx.x * ch, hi = min(m4, lo + ch), tid = threadIdx.x;
    if (rank == 1) {
        const float4 * s4 = (const float4 *) (src + elem0);
        float4 * m4p = (float4 *) mine;
        for (int i = lo + tid; i < hi; i += 256) m4p[i] = s4[i];
        if (blockIdx.x == 0 && tid < (m & 3)) mine[4 * m4 + tid] = src[elem0 + 4 * m4 + tid];
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            *(volatile int *) (f_mine + blockIdx.x * TS_FS) = seq;
            __threadfence_system();
            const volatile int * fo = f_other + blockIdx.x * TS_FS;
            if (!ts_failed()) {
                const unsigned long long t0 = wall_clock64();
                for (unsigned p = 0; (int32_t) ((uint32_t) *fo - (uint32_t) seq) < 0; ++p) {
                    __builtin_amdgcn_s_sleep(2);
                    if ((p & 63u) == 63u && ts_failed()) break;
                    if (limit && wall_clock64() - t0 > limit) { ts_trip_seq(err, seq); break; }
                }
            }
        }
    } else {
        if (tid == 0) {
            const volatile int * fo = f_other + blockIdx.x * TS_FS;
            if (!ts_failed()) {
                const unsigned long long t0 = wall_clock64();
                for (unsigned p = 0; (int32_t) ((uint32_t) *fo - (uint32_t) seq) < 0; ++p) {
                    __builtin_amdgcn_s_sleep(2);
                    if ((p & 63u) == 63u && ts_failed()) break;
                    if (limit && wall_clock64() - t0 > limit) { ts_trip_seq(err, seq); break; }
                }
            }
        }
        __syncthreads();
        __threadfence_system();
        if ((v_loc & 3) == 0 && (dst_stride & 3) == 0 && (dst_col_off & 3) == 0 && (elem0 & 3) == 0) {
            const float4 * o4 = (const float4 *) other;
            float4 * d4 = (float4 *) dst;
            const int64_t vl4 = v_loc >> 2, ds4 = dst_stride >> 2, co4 = dst_col_off >> 2, e04 = elem0 >> 2;
            for (int i = lo + tid; i < hi; i += 256) {
                const int64_t g4 = e04 + i;
                const int64_t col = g4 / vl4;
                const int64_t off4 = g4 - col * vl4;
                d4[col * ds4 + co4 + off4] = o4[i];
            }
            if (blockIdx.x == 0 && tid < (m & 3)) {
                const int64_t g = elem0 + 4 * m4 + tid;
                const int64_t col = g / v_loc;
                dst[col * dst_stride + dst_col_off + (g - col * v_loc)] = other[4 * m4 + tid];
            }
        } else {
            const int ch1 = (m + (int) gridDim.x - 1) / (int) gridDim.x;
            const int lo1 = (int) blockIdx.x * ch1, hi1 = min(m, lo1 + ch1);
            for (int i = lo1 + tid; i < hi1; i += 256) {
                const int64_t g = elem0 + i;
                const int64_t col = g / v_loc;
                dst[col * dst_stride + dst_col_off + (g - col * v_loc)] = other[i];
            }
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            *(volatile int *) (f_mine + blockIdx.x * TS_FS) = seq;
            __threadfence_system();
        }
    }
}

// the pinned buffers of the all-reduce: per rank 2 slots (a rank is at most one sum ahead of its peer) and their flags. The kernels take slot
// 0's pointers and the sequence number (QInt: a decode graph's comes from the device), whose low bit is the slot
struct TsComm {
    int n = 2;                            // ranks
    int dev[G9_MAX_CARDS] = {0, 1};
    // more than two ranks: every sum is CommN's (seq counts them), and none of the two-rank buffers below exist
    static constexpr size_t CN_FLOATS = (size_t) 1 << 20;   // floats a call (4 MiB)
    std::unique_ptr<CommN> many;
    float * buf[2] = {};      // host pointers: 2 slots of TS_FLOATS a rank
    int * flags = nullptr;    // [rank][slot][TS_NB] x TS_FS
    int * err = nullptr;      // ts_wait.h: TS_ERR ints a rank
    float * dbuf[2][2] = {};  // device pointers: [card of rank r][buffer of rank q]
    int * dflags[2] = {};
    int * dfl[2][2] = {};     // [card of rank r][flags of rank q], slot 0 (rs_p2p.inc may move rank q's into the other card's VRAM)
    int * derr[2] = {};
    unsigned long long limit[2] = {};
    uint32_t seq[G9_MAX_CARDS] = {};
    uint32_t lm_seq[G9_MAX_CARDS] = {};      // CommN (n > 2): rank r's send count on channel r -> 0 (G9_TS_LM)
    uint32_t lm_seq_r0[G9_MAX_CARDS] = {};   // CommN (n > 2): rank 0's recv count on channel peer -> 0 (G9_TS_LM)
    // the row split's FFN kernel (qwen4_rsplit.inc): its own buffers, flags and sequence. [card of rank r][buffer of rank q]
    static constexpr size_t RS_INTS = (size_t) 1 << 18, RS_FLAGS = (size_t) 2 * 64 * TS_FS;
    int * rbuf[2] = {}, * rflg[2] = {}, * rb[2][2] = {}, * rf[2][2] = {};
    uint32_t seq2[G9_MAX_CARDS] = {};
    float * stg[2] = {};      // join through the copy engine: per rank [its packed half][the other half], TS_FLOATS each
    static constexpr size_t FLAG_INTS = (size_t) 2 * 2 * TS_NB * TS_FS;
    // long sums (k_ts_suml): per rank 2 slots of TSL_FLOATS and of a flag a piece; their own sequence. G9_TS_LONG: blocks of the kernel (0: off)
    static constexpr size_t LF_INTS = TSL_FLAGS;
    float * lbuf[2] = {}, * lb[2][2] = {};
    int * lflg[2] = {}, * lf[2][2] = {};
    uint32_t seq3[G9_MAX_CARDS] = {};
    // a decode graph's pass (qwen4_graph.inc): rank r's numbers count from these, its seq, seq2, seq3 at the pass's start, which are in its card's Q4Step
    bool dg[G9_MAX_CARDS] = {};
    uint32_t q0[G9_MAX_CARDS][3] = {};
    bool nog[G9_MAX_CARDS] = {};   // set by what has no graph form (join: its slot is in host pointers): the pass may run, not be captured
    template <int Q4Step::*N> QInt<N> sq(int r, uint32_t q) const {
        const int k = N == &Q4Step::seq ? 0 : N == &Q4Step::seq2 ? 1 : 2;
        return dg[r] ? DInt::rel((int) (q - q0[r][k])) : DInt((int) q);
    }
    // G9_TS_F16: long sums cross the bus as fp16: 1 only those of fp16 values (a prefill GEMM's outputs: the same bits), 2 a prefill chunk's FFN
    // outputs too (the default on gfx900), 0 none
#ifdef G9_GFX900
    static constexpr int F16 = 2;
#else
    static constexpr int F16 = 0;
#endif
    static int f16() { static const int v = getenv("G9_TS_F16") ? atoi(getenv("G9_TS_F16")) : F16; return v; }
    static int lblk() { static const int v = getenv("G9_TS_LONG") ? atoi(getenv("G9_TS_LONG")) : 16; return v; }
    static bool trace_on() { static const bool on = getenv("G9_RS_TRACE") && atoi(getenv("G9_RS_TRACE")) != 0; return on; }
    void trace_pre(int r, hipStream_t s, const char * op, uint32_t q, size_t n, int extra = -1) const {
        if (!trace_on()) return;
        if (extra >= 0) fprintf(stderr, "rs-trace: card %d (rank %d) pre %s seq=%u n=%zu layer=%d\n", dev[r], r, op, q, n, extra);
        else fprintf(stderr, "rs-trace: card %d (rank %d) pre %s seq=%u n=%zu\n", dev[r], r, op, q, n);
        fflush(stderr);
        G9_CK(hipStreamSynchronize(s));
        wait_check();
        if (extra >= 0) fprintf(stderr, "rs-trace: card %d (rank %d) run %s seq=%u n=%zu layer=%d\n", dev[r], r, op, q, n, extra);
        else fprintf(stderr, "rs-trace: card %d (rank %d) run %s seq=%u n=%zu\n", dev[r], r, op, q, n);
        fflush(stderr);
    }
    void trace_post(int r, hipStream_t s, const char * op, uint32_t q, size_t n, int extra = -1) const {
        if (!trace_on()) return;
        G9_CK(hipStreamSynchronize(s));
        check();
        if (extra >= 0) fprintf(stderr, "rs-trace: card %d (rank %d) ok  %s seq=%u n=%zu layer=%d\n", dev[r], r, op, q, n, extra);
        else fprintf(stderr, "rs-trace: card %d (rank %d) ok  %s seq=%u n=%zu\n", dev[r], r, op, q, n);
        fflush(stderr);
    }
    int * fl(int r, int q, int slot = 0) const { return dfl[r][q] + (size_t) slot * TS_NB * TS_FS; }
    // G9_RS_P2P (rs_p2p.inc): p2p[q] set: rank q's halves and flags are in card q^1's VRAM (p2p_mem[q]), written over P2P, read locally
    bool p2p[2] = {}, p2p_long = false;
    void * p2p_mem[2] = {};
    void p2p_init();
    void p2p_free();

    explicit TsComm(const std::vector<int> & devs) : n((int) devs.size()) {
        std::copy(devs.begin(), devs.end(), dev);
        if (n > 2) {
            many = std::make_unique<CommN>(devs, CN_FLOATS);
            G9_CK(hipSetDevice(dev[0]));
            return;
        }
        const unsigned fl = hipHostMallocCoherent | hipHostMallocPortable | hipHostMallocMapped;
        for (int r = 0; r < 2; ++r) {
            G9_CK(hipHostMalloc((void **) &rbuf[r], RS_INTS * 4, fl));
            G9_CK(hipHostMalloc((void **) &rflg[r], RS_FLAGS * 4, fl));
            memset(rflg[r], 0, RS_FLAGS * 4);
            if (lblk() > 0) {
                G9_CK(hipHostMalloc((void **) &lbuf[r], 2 * TSL_FLOATS * 4, fl));
                G9_CK(hipHostMalloc((void **) &lflg[r], 2 * LF_INTS * 4, fl));
                memset(lflg[r], 0, 2 * LF_INTS * 4);
            }
        }
        for (int r = 0; r < 2; ++r) G9_CK(hipHostMalloc((void **) &buf[r], 2 * TS_FLOATS * 4, fl));
        G9_CK(hipHostMalloc((void **) &flags, FLAG_INTS * 4, fl));
        G9_CK(hipHostMalloc((void **) &err, 2 * TS_ERR * 4, fl));
        memset(flags, 0, FLAG_INTS * 4);
        memset(err, 0, 2 * TS_ERR * 4);
        for (int r = 0; r < 2; ++r) {
            G9_CK(hipSetDevice(dev[r]));
            for (int q = 0; q < 2; ++q) G9_CK(hipHostGetDevicePointer((void **) &dbuf[r][q], buf[q], 0));
            for (int q = 0; q < 2; ++q) {
                G9_CK(hipHostGetDevicePointer((void **) &rb[r][q], rbuf[q], 0));
                G9_CK(hipHostGetDevicePointer((void **) &rf[r][q], rflg[q], 0));
                if (!lbuf[q]) continue;
                G9_CK(hipHostGetDevicePointer((void **) &lb[r][q], lbuf[q], 0));
                G9_CK(hipHostGetDevicePointer((void **) &lf[r][q], lflg[q], 0));
            }
            G9_CK(hipHostGetDevicePointer((void **) &dflags[r], flags, 0));
            for (int q = 0; q < 2; ++q) dfl[r][q] = dflags[r] + (size_t) q * 2 * TS_NB * TS_FS;
            G9_CK(hipHostGetDevicePointer((void **) &derr[r], err, 0));
            derr[r] += r * TS_ERR;
            G9_CK(hipMalloc((void **) &stg[r], 2 * TS_FLOATS * 4));
            int khz = 0;
            G9_CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev[r]));
            const int ws = wait_limit_s();
            limit[r] = ws > 0 ? (unsigned long long) (khz > 0 ? khz : 100000) * 1000ull * (unsigned) ws : 0ull;
            unsigned z = 0;
            G9_CK(hipMemcpyToSymbol(HIP_SYMBOL(g9_ts_fail), &z, sizeof z));
            G9_CK(hipMemcpyToSymbol(HIP_SYMBOL(g9_ts_cnt), &z, sizeof z));
        }
        p2p_init();
        if (dev[0] != dev[1] && ts_probe_enabled()) {
            for (int q = 0; q < 2; ++q) {
                if (p2p[q]) continue;   // P2P direction already verified in p2p_init()
                const LinkProbeResult pr = probe_gpu_link(dev[q], dev[q ^ 1], dbuf[q][q], dbuf[q ^ 1][q], 2 * TS_FLOATS * 4);
                if (!pr.ok) {
                    const int dw = dev[q], dr = dev[q ^ 1];
                    release();
                    G9_CK(hipSetDevice(dev[0]));
                    throw std::runtime_error(ts_host_probe_error(dw, dr, pr.detail));
                }
            }
        }
        G9_CK(hipSetDevice(dev[0]));
    }
    void release() {
        p2p_free();
        for (int r = 0; r < 2; ++r) if (buf[r]) { (void) hipHostFree(buf[r]); buf[r] = nullptr; }
        for (int r = 0; r < 2; ++r) {
            if (rbuf[r]) { (void) hipHostFree(rbuf[r]); rbuf[r] = nullptr; }
            if (rflg[r]) { (void) hipHostFree(rflg[r]); rflg[r] = nullptr; }
        }
        for (int r = 0; r < 2; ++r) {
            if (lbuf[r]) { (void) hipHostFree(lbuf[r]); lbuf[r] = nullptr; }
            if (lflg[r]) { (void) hipHostFree(lflg[r]); lflg[r] = nullptr; }
        }
        for (int r = 0; r < 2; ++r) if (stg[r]) { (void) hipSetDevice(dev[r]); (void) hipFree(stg[r]); stg[r] = nullptr; }
        if (flags) { (void) hipHostFree(flags); flags = nullptr; }
        if (err) { (void) hipHostFree(err); err = nullptr; }
    }
    ~TsComm() { release(); }
    // rank r's half of x[0, n) plus the other's, in place, on stream s of rank r's card
    size_t spo[2] = {}, spt[2] = {};   // a sum of spt[r] floats (0: none): rank r wants its own spo[r] of them only, rank 0's first (q4_body_pf)
    // rank r's ns floats at src -> the other card, the other's nd floats -> dst (add: added to it). Multiples of TSL_PC
    void xch(int r, float * src, size_t ns, float * dst, size_t nd, hipStream_t s, bool half, bool add) {
        for (size_t o = 0; o < std::max(ns, nd); o += TSL_FLOATS) {
            const uint32_t q = ++seq3[r];
            auto np = [&](size_t n) { return o < n ? (int) (std::min(TSL_FLOATS, n - o) / TSL_PC) : 0; };
            auto * kern = half ? (add ? k_ts_xch<true, true> : k_ts_xch<true, false>) : (add ? k_ts_xch<false, true> : k_ts_xch<false, false>);
            const char * op = add ? (half ? "xch_add_f16" : "xch_add") : (half ? "xch_f16" : "xch");
            trace_pre(r, s, op, q, std::max(ns, nd) - o);
            kern<<<(unsigned) lblk(), 256, 0, s>>>(src + o, np(ns), dst + o, np(nd), lb[r][r], lb[r][r ^ 1], lf[r][r], lf[r][r ^ 1],
                                                   sq<&Q4Step::seq3>(r, q), derr[r], limit[r]);
            trace_post(r, s, op, q, std::max(ns, nd) - o);
        }
    }
    // half: cross as fp16 (long sums of two ranks only)
    void sum(int r, float * x, size_t n, hipStream_t s, bool half = false) {
        if (many) {
            if (dg[r]) nog[r] = true;   // plain launches with the host's count: not captured
            for (size_t o = 0; o < n; o += CN_FLOATS) {
                const uint32_t q = ++seq[r];
                const int m = (int) std::min(CN_FLOATS, n - o);
                trace_pre(r, s, "comm_n", q, (size_t) m);
                many->allreduce_f32(r, s, x + o, m, q);
                trace_post(r, s, "comm_n", q, (size_t) m);
            }
            return;
        }
        if (spt[r] && n == spt[r]) {
            const size_t own = spo[r], oth = n - own;
            xch(r, x + (r ? 0 : own), oth, x + (r ? oth : 0), own, s, half, true);
            return;
        }
        if (lbuf[0] && n >= TS_FLOATS / 2 && n % TSL_PC == 0) {
            for (size_t o = 0; o < n; o += TSL_FLOATS) {
                const size_t m = std::min(TSL_FLOATS, n - o);
                const uint32_t q = ++seq3[r];
                auto * kern = half ? k_ts_suml<true> : k_ts_suml<false>;
                const char * op = half ? "suml_f16" : "suml";
                trace_pre(r, s, op, q, m);
                kern<<<(unsigned) lblk(), 256, 0, s>>>(x + o, lb[r][r], lb[r][r ^ 1], (int) (m / TSL_PC), lf[r][r], lf[r][r ^ 1],
                                                       sq<&Q4Step::seq3>(r, q), derr[r], limit[r]);
                trace_post(r, s, op, q, m);
            }
            return;
        }
        for (size_t o = 0; o < n; o += TS_FLOATS) {
            const int m = (int) std::min(TS_FLOATS, n - o);
            const uint32_t q = ++seq[r];
            static const int g = getenv("G9_TS_G") && atoi(getenv("G9_TS_G")) >= 64 ? atoi(getenv("G9_TS_G")) : 256;   // floats a block (PCIe latency: more blocks for short sums)
            const int nb = std::max(1, std::min(TS_NB, (m + g - 1) / g));
            int * fm = fl(r, r), * fo = fl(r, r ^ 1);
            trace_pre(r, s, "sum", q, (size_t) m);
            k_ts_sum<<<nb, 256, 0, s>>>(x + o, dbuf[r][r], dbuf[r][r ^ 1], m, fm, fo, sq<&Q4Step::seq>(r, q),
                                        derr[r], limit[r]);
            trace_post(r, s, "sum", q, (size_t) m);
        }
    }
    // sum() of nt rows of E where rank r keeps its own columns only (rank 0 the first (nt + 1) / 2): sends its partial of the other card's
    // rows, adds the other's partial of its own. The other card's rows of x keep this card's partial. At most TS_FLOATS a direction
    void sum_own(int r, float * x, int nt, int E, hipStream_t s) {
        const int n0 = (nt + 1) / 2, c0 = r ? n0 : 0, nr = r ? nt - n0 : n0, p0 = r ? 0 : n0, np = nt - nr;
        const uint32_t q = ++seq[r];
        const int nb = std::max(1, std::min(TS_NB, (n0 * E + 255) / 256));
        int * fm = fl(r, r), * fo = fl(r, r ^ 1);
        trace_pre(r, s, "sum_own", q, (size_t) nt * E);
        k_ts_sum_own<<<nb, 256, 0, s>>>(x + (size_t) p0 * E, np * E, x + (size_t) c0 * E, nr * E, dbuf[r][r],
                                        dbuf[r][r ^ 1], fm, fo, sq<&Q4Step::seq>(r, q), derr[r], limit[r]);
        trace_post(r, s, "sum_own", q, (size_t) nt * E);
    }
    void join(int r, const void * src, int64_t ss, void * dst, int64_t ds, int w, int n, hipStream_t s);   // qwen4_rsplit.inc
    // Sharded output.weight gather (G9_TS_LM=1): ranks 1..n-1 send their [nt][v_loc] logits at src into rank 0's
    // dst[col][peer * dst_col_off + ..] (stride dst_stride). dst_col_off defaults to v_loc (pass v_off_ for partial MTP vocab).
    void gather_lm(int r, float * dst, int64_t dst_stride, const float * src, int64_t v_loc, int nt, hipStream_t s, int64_t dst_col_off = -1) {
        if (dst_col_off < 0) dst_col_off = v_loc;
        if (v_loc <= 0 || nt <= 0) return;
        if (many) {
            if (dg[r]) nog[r] = true;
            for (int col = 0; col < nt; ++col) {
                for (size_t o = 0; o < (size_t) v_loc; o += CN_FLOATS) {
                    const int m = (int) std::min(CN_FLOATS, (size_t) v_loc - o);
                    if (r > 0) {
                        const uint32_t q = ++lm_seq[r];
                        trace_pre(r, s, "lm_send", q, (size_t) m);
                        many->send_f32(r, 0, s, src + (size_t) col * v_loc + o, m, q);
                        trace_post(r, s, "lm_send", q, (size_t) m);
                    } else {
                        for (int peer = 1; peer < n; ++peer) {
                            const uint32_t q = ++lm_seq_r0[peer];
                            trace_pre(0, s, "lm_recv", q, (size_t) m, peer);
                            many->recv_f32(peer, 0, s, dst + (size_t) col * dst_stride + (size_t) peer * dst_col_off + o, m, q);
                            trace_post(0, s, "lm_recv", q, (size_t) m, peer);
                        }
                    }
                }
            }
            return;
        }
        const int64_t total = (int64_t) nt * v_loc;
        for (int64_t o = 0; o < total; o += (int64_t) TS_FLOATS) {
            const int m = (int) std::min<int64_t>((int64_t) TS_FLOATS, total - o);
            const uint32_t q = ++seq[r];
            const int nb = std::max(1, std::min(TS_NB, (m + 1023) / 1024));
            int * fm = fl(r, r), * fo = fl(r, r ^ 1);
            trace_pre(r, s, "lm_gather", q, (size_t) m);
            k_ts_lm_gather<<<nb, 256, 0, s>>>(r, dst, dst_stride, dst_col_off, src, v_loc, o, m,
                                              dbuf[r][r], dbuf[r][r ^ 1], fm, fo, sq<&Q4Step::seq>(r, q), derr[r], limit[r]);
            trace_post(r, s, "lm_gather", q, (size_t) m);
        }
    }
    // G9_SPLIT_CANCEL: a fanned prefill's chunk-start handshake (Qwen35::pf_split_edge), host memory only. Each rank counts the
    // chunk starts it reaches (pf_t[r]); rank r > 0 posts its count in pf_arr[r] and waits for rank 0's word pf_dec = count << 1 | stop.
    // Reset by ts_run before it posts a job (the other ranks idle); PF_CLOSED: that rank left its call by a throw (no wait hangs).
    static constexpr int PF_CLOSED = INT_MAX;
    int pf_t[G9_MAX_CARDS] = {};
    std::atomic<int> pf_arr[G9_MAX_CARDS] = {}, pf_dec{0};
    void pf_reset() {
        for (int r = 0; r < n; ++r) { pf_t[r] = 0; pf_arr[r].store(0, std::memory_order_relaxed); }
        pf_dec.store(0, std::memory_order_relaxed);
    }
    void check() const {
        if (many) {
            const int e = many->check_err();
            if (!e) return;
            fprintf(stderr, "g9: tensor split: an all-reduce waited too long for the other cards (sum %d): the ranks diverged\n", e);
        } else {
            int e[2 * TS_ERR];
            for (int i = 0; i < 2 * TS_ERR; ++i) e[i] = ((volatile int *) err)[i];
            const std::string why = ts_wait_error(e, dev, wait_limit_s());
            if (why.empty()) return;
            fprintf(stderr, "g9: tensor split: %s\n", why.c_str());
        }
        // what each rank's host thread has queued (the other threads may still run: a snapshot). Equal counts: a card is stuck or a
        // buffer is wrong; unequal: one host thread stopped, or took another path
        for (int r = 0; r < n; ++r)
            fprintf(stderr, "g9: queued by rank %d: sums and joins %u, ffn %u, long sums %u; chunk starts %d\n", r, seq[r], seq2[r], seq3[r], pf_t[r]);
        abort();
    }
};
#include "rs_p2p.inc"   // G9_RS_P2P

// the host thread of a rank past 0: one job at a time
class TsWorker {
public:
    explicit TsWorker(int dev, bool bal = false) : bal_(bal), th_([this, dev] { loop(dev); }) {}
    ~TsWorker() {
        { std::lock_guard<std::mutex> l(m_); quit_ = true; posted_.fetch_add(1); }
        cv_.notify_one();
        th_.join();
    }
    // returns the job's ticket (wait's argument)
    uint64_t post(std::function<void()> f) {
        uint64_t t;
        { std::lock_guard<std::mutex> l(m_); job_ = std::move(f); t = posted_.fetch_add(1) + 1; }
        cv_.notify_one();
        return t;
    }
    // waits for job t; returns what it threw (null: nothing). done_ is the ticket of the job that ended last: jobs run inside
    // a job (serve) end before it, so done_ == t only once t itself ended
    std::exception_ptr wait(uint64_t t) {
        while (done_.load(std::memory_order_acquire) != t) relax();
        std::exception_ptr e = ex_;
        ex_ = nullptr;
        return e;
    }
    // row split, a prefill between two chunks (Qwen35::pf_yield). Rank 1's job (its prefill) calls serve() there: it runs
    // the jobs rank 0 posts meanwhile (rank 0's yield_fn: decode rounds, another prompt's read, each call fanned out as at
    // the top level) until rank 0 calls release(); false: rank 0's yield threw (rank 1 then stops its read too). Rank 0
    // first waits in arrive() until rank 1 is there (nothing of rank 1's chunk still runs on the host: rank 0's calls may
    // use rank 1's stream and shared state, as when the worker is idle); false: job t (rank 1's prefill) ended instead.
    bool serve() {
        arrived_.store(true, std::memory_order_release);
        for (;;) {
            const auto t0 = std::chrono::steady_clock::now();
            while (posted_.load() == seen_ && !rel_.load() && std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(2))
                relax();
            std::function<void()> f;
            uint64_t t;
            {
                std::unique_lock<std::mutex> l(m_);
                cv_.wait(l, [&] { return posted_.load() != seen_ || rel_.load(); });
                if (posted_.load() == seen_) return rel_.exchange(0) == 1;   // rank 0 posts nothing after release
                t = seen_ = posted_.load();
                f = std::move(job_);
            }
            run(f, t);
        }
    }
    bool arrive(uint64_t t) {
        for (;;) {
            if (arrived_.exchange(false, std::memory_order_acq_rel)) return true;
            if (done_.load(std::memory_order_acquire) == t) return false;
            relax();
        }
    }
    void release(bool stop) {
        { std::lock_guard<std::mutex> l(m_); rel_.store(stop ? 2 : 1); }
        cv_.notify_one();
    }
private:
    void relax() const {
        if (bal_) { for (int i = 0; i < 16; ++i) __builtin_ia32_pause(); }
        else std::this_thread::yield();
    }
    void run(std::function<void()> & f, uint64_t t) {
        try { f(); } catch (...) { ex_ = std::current_exception(); }
        done_.store(t, std::memory_order_release);
    }
    void loop(int dev) {
        G9_CK(hipSetDevice(dev));
        for (;;) {
            // spin a little (decode posts every few ms), then sleep
            const auto t0 = std::chrono::steady_clock::now();
            while (posted_.load() == seen_ && std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(2))
                relax();
            std::function<void()> f;
            uint64_t t;
            {
                std::unique_lock<std::mutex> l(m_);
                cv_.wait(l, [&] { return posted_.load() != seen_; });
                t = seen_ = posted_.load();
                if (quit_) return;
                f = std::move(job_);
            }
            run(f, t);
        }
    }
    std::mutex m_;
    std::condition_variable cv_;
    std::function<void()> job_;
    std::atomic<uint64_t> posted_{0}, done_{0};
    uint64_t seen_ = 0;                  // the worker thread's: the last job it took (loop or serve)
    std::atomic<bool> arrived_{false};   // serve: rank 1 is at the chunk boundary
    std::atomic<int> rel_{0};            // release: 1 go on, 2 stop
    std::exception_ptr ex_;
    bool quit_ = false;
    const bool bal_;
    std::thread th_;   // last: starts after the members above exist
};

// ts_slice (the tensor split's cut, which this row split reuses for the heads) and ts_config: src/core/tsplit_cut.h, shared with the fit check

// the row split's cut (G9_RSPLIT): the heads' input rows, the trunk's routed experts' and the lm head's output rows
// G9_RS_KO: the trunk's attn_output and ssm_out cut by columns as the tensor split's (each card the columns of its own
// heads), their two partial outputs summed (TsComm::sum) instead of joining the heads' outputs for a whole matrix a card.
// Default on for MoE (Qwen4 UD-Q4_K_XL, dual MI25: decode +5-6 %, 180 MB a card less; another sum order: g9-kld 4 x 512
// decode 0.0295 vs 0.0283, prefill 0.0144 vs 0.0173, within the noise), off for dense (not measured). 0 / 1 forces it.
static bool rs_ko(const QwenConfig & c) {
    static const int e = getenv("G9_RS_KO") ? atoi(getenv("G9_RS_KO")) : -1;
    return e < 0 ? c.moe : e != 0;
}
// G9_RS_FFN_COL: the trunk's routed experts' down cut by columns (each card the 256 intermediate channels its gate / up
// rows make), so rs::k_ffn needs no exchange of the SwiGLU halves: each card sums its half of every output row and one
// exchange adds the two partial outputs. Default on for qwen4 MoE; another sum order (KLD-gated). 0: the row cut.
static bool rs_fcol(const QwenConfig & c) {
    static const int e = getenv("G9_RS_FFN_COL") ? atoi(getenv("G9_RS_FFN_COL")) : -1;
    return e < 0 ? (c.moe && c.qwen4) : e != 0;
}
// G9_RS_MTP: an MTP head's routed experts (Q4_K / Q5_K / Q6_K / Q8_0) and attn_output are cut as the trunk's
// (k_ffm/k_ffn or sharded layer_moe, rs_ksum), so a draft step reads half of them a card and each card holds half.
// Default on for qwen4 MoE; it changes the drafts' sum order only (the verify does not read them). 0: whole.
static bool rs_mtp(const QwenConfig & c) {
    static const int e = getenv("G9_RS_MTP") ? atoi(getenv("G9_RS_MTP")) : -1;
    return c.moe && c.qwen4 && rs_fcol(c) && rs_ko(c) && e != 0;
}
// G9_RS_SHEXP: shard ffn_{gate,up}_shexp by rows (dim=1, 512->256) and ffn_down_shexp by cols (dim=0, 512->256) on
// G9_RSPLIT=0,1 with G9_RS_FFN_COL=1 (-64 MiB/card, zero extra PCIe sync). Default 1 when G9_VRAM_TIGHT=1, else 0.
static bool rs_shexp(const QwenConfig & c) {
    static const bool on = Q4VramTightCfg::from_env().rs_shexp;
    return c.moe && c.qwen4 && rs_fcol(c) && on;
}
static TensorSlice rs_slice(const QwenConfig & c, const TensorInfo & t) {
    TensorSlice s;
    auto has = [&](const char * n) { return t.name.find(n) != std::string::npos; };
    if (t.name == "output.weight" || t.name == "token_embd.weight") s = {1, 2 * Qwen35::RS_RUN};
    else if (t.name.rfind("blk.", 0) != 0) return {};
    else if (has(".attn_q.weight") || has(".attn_k.weight") || has(".attn_v.weight")) s = ts_slice(c, t);   // the MTP block's too
    else if (!c.moe && (has(".ffn_gate.weight") || has(".ffn_up.weight") || has(".ffn_down.weight"))) s = {1, t.ne[1]};   // Qwen3.8-27B, its MTP block's too
    else if (std::stoi(t.name.substr(4)) >= c.n_layer && !(rs_mtp(c) && q4_rs_mtp_type_ok((int) t.type))) return {};
    else if (has(".attn_output.weight") || has(".ssm_out.weight")) { if (!rs_ko(c)) return {}; s = ts_slice(c, t); }   // whole rows of heads, or G9_RS_KO
    else if (has(".ffn_down_exps.weight") && rs_fcol(c)) s = {0, t.ne[0]};   // G9_RS_FFN_COL: columns
    else if (has(".ffn_gate_exps.weight") || has(".ffn_up_exps.weight") || has(".ffn_down_exps.weight")) s = {1, t.ne[1]};
    else if (rs_shexp(c) && (has(".ffn_gate_shexp.weight") || has(".ffn_up_shexp.weight"))) {
        if (q4_rs_shexp_slice_dim(t.name.c_str(), t.ne[0], t.ne[1], ggml_blck_size(t.type)) == 1) s = {1, t.ne[1]};
    }
    else if (rs_shexp(c) && has(".ffn_down_shexp.weight")) {
        if (q4_rs_shexp_slice_dim(t.name.c_str(), t.ne[0], t.ne[1], ggml_blck_size(t.type)) == 0) s = {0, t.ne[0]};
    }
    else if (has(".attn_") || has(".ssm_")) s = ts_slice(c, t);
    s.same = true;
    s.full = !c.moe;
    return s;
}

// what rank 0 owns. Destroyed cleanly: stop the workers, drain & destroy the other ranks on their cards, drain card 0, then free comm
struct TsGroup {
    TsComm comm;
    std::vector<std::unique_ptr<Qwen35>> ranks;       // ranks 1 .. n - 1
    std::vector<std::unique_ptr<TsWorker>> workers;   // and their threads
    Qwen35 * peer = nullptr;       // rank 1 and its thread: the row split's other card
    TsWorker * worker = nullptr;
    bool inside = false;   // a fanned-out call is running: its inner calls (prefill -> forward_n -> ..) stay local
    bool met = false;      // G9_SPLIT_CANCEL (tensor split): the other ranks wait at a prefill chunk's start (their threads queue nothing; rank 0 may use their streams)
    std::array<uint64_t, G9_MAX_CARDS> job{};   // the workers' tickets of it (TsWorker::post)
    explicit TsGroup(const std::vector<int> & devs) : comm(devs) {}
    void close() {
        worker = nullptr;
        workers.clear();
        peer = nullptr;
        for (size_t k = 0; k < ranks.size(); ++k) {   // all drained before the first goes: a rank's last kernels may wait for another's
            (void) hipSetDevice(comm.dev[k + 1]);
            (void) hipDeviceSynchronize();
        }
        for (size_t k = 0; k < ranks.size(); ++k) {
            (void) hipSetDevice(comm.dev[k + 1]);
            ranks[k].reset();
        }
        ranks.clear();
        (void) hipSetDevice(comm.dev[0]);
    }
    ~TsGroup() {
        int prev = -1;
        (void) hipGetDevice(&prev);
        close();
        (void) hipDeviceSynchronize();
        if (prev >= 0 && prev != comm.dev[0]) (void) hipSetDevice(prev);
    }
};
// rs_config() lives in src/core/tsplit_cut.h, shared with the fit check
