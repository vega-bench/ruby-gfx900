// The N-card collectives of comm_n.h. Build with -ffp-contract=off as the model kernels (the kernels only add, but the bits are the point).
#include "comm_n.h"
#include "dgraph.h"
#include <chrono>
#include <thread>

namespace g9 {

namespace {

constexpr int CN_NB = 64;    // blocks of a kernel at most (each with its own flag)
constexpr int CN_FS = 16;    // ints between flags (a cache line)
constexpr int CN_BS = 256;   // threads a block
constexpr size_t CN_FLAG_BYTES = (size_t) 2 * CN_NB * CN_FS * 4;

// the blocks of a call: a function of n alone, so that all ranks agree (GlTsComm::sum's sizes)
int cn_blocks(int n) { return std::max(1, std::min(n <= 16384 ? 8 : CN_NB, (n + 1023) / 1024)); }

// what a waiting kernel needs
struct CnWait { int * err; unsigned long long limit; };

// a flag has not reached seq yet. Numbers wrap, so the difference is taken unsigned
__host__ __device__ __forceinline__ bool cn_behind(int have, int seq) { return (int32_t) ((uint32_t) have - (uint32_t) seq) < 0; }
// a number as an error code: never 0
__host__ __device__ __forceinline__ int cn_code(int seq) { return seq ? seq : -1; }

__device__ __forceinline__ int cn_seq(uint32_t seq, const int * d_seq) {
    return (int) (d_seq ? seq + (uint32_t) dint_base(*d_seq) : seq);
}

__device__ __forceinline__ void cn_raise(int * flag, int seq) {
    *(volatile int *) flag = seq;
    __threadfence_system();
}

// one thread: spin until *flag reaches seq, never longer than limit. After an earlier failure of this rank the wait is cut to
// limit / 4096 (7 ms of 30 s), so the rest of a queued pass drains instead of waiting 30 s a collective
__device__ __forceinline__ void cn_spin(const int * flag, int seq, int code, const CnWait & w) {
    const volatile int * f = flag;
    const unsigned long long t0 = wall_clock64();
    bool looked = false;
    while (cn_behind(*f, seq)) {
        __builtin_amdgcn_s_sleep(2);
        const unsigned long long dt = wall_clock64() - t0;
        if (dt > w.limit) { *(volatile int *) w.err = cn_code(code); break; }   // never hang the card
        if (!looked && dt > (w.limit >> 12)) { looked = true; if (*(volatile int *) w.err) break; }
    }
}

// the pointers of a slot of a mailbox
__device__ __forceinline__ char * cn_data(char * box, size_t slot_bytes, int sl) { return box + sl * slot_bytes; }
__device__ __forceinline__ int * cn_flag(char * box, size_t slot_bytes, int sl, int b) {
    return (int *) (box + 2 * slot_bytes) + (sl * CN_NB + b) * CN_FS;
}

__device__ __forceinline__ float4 cn_add(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
__device__ __forceinline__ void cn_widen(uint4 u, float4 & lo, float4 & hi) {   // 8 halves
    const float2 a = __half22float2(__builtin_bit_cast(__half2, u.x)), b = __half22float2(__builtin_bit_cast(__half2, u.y));
    const float2 c = __half22float2(__builtin_bit_cast(__half2, u.z)), d = __half22float2(__builtin_bit_cast(__half2, u.w));
    lo = make_float4(a.x, a.y, b.x, b.y);
    hi = make_float4(c.x, c.y, d.x, d.y);
}

// No __restrict__ on the pointers below: a mailbox is written by another card while the kernel runs.

template <int K> struct BflyArgs {
    const void * in;       // f32: x; f16: the halves
    float * x;             // the result (f32: = in)
    char * out[K], * inb[K];   // stage s: the partner's mailbox, and this rank's from the partner
    size_t slot_bytes;
    const int * d_seq;
    CnWait w;
    int n;
    uint32_t seq;
};

// one fp32 stage of a block: x[4 lo, 4 hi) and, in block 0, the tail x[t0, n). All threads of the block
__device__ __forceinline__ void cn_stage(float * x, char * out, const char * in, int lo, int hi, int t0, int n, int * f_out,
        const int * f_in, int seq, const CnWait & w) {
    const int tid = threadIdx.x;
    const bool tail = blockIdx.x == 0 && tid < n - t0;
    for (int i = lo + tid; i < hi; i += CN_BS) ((float4 *) out)[i] = ((const float4 *) x)[i];
    if (tail) ((float *) out)[t0 + tid] = x[t0 + tid];
    __threadfence_system();
    __syncthreads();
    if (tid == 0) { cn_raise(f_out, seq); cn_spin(f_in, seq, seq, w); }
    __syncthreads();
    __threadfence_system();
    for (int i = lo + tid; i < hi; i += CN_BS) ((float4 *) x)[i] = cn_add(((const float4 *) x)[i], ((const float4 *) in)[i]);
    if (tail) x[t0 + tid] += ((const float *) in)[t0 + tid];
}

// N = 2^K ranks: K exchanges in one launch, block by block (a block goes on to stage s + 1 without waiting for the others)
template <int K>
__global__ void __launch_bounds__(CN_BS) k_cn_bfly(BflyArgs<K> a) {
    const int seq = cn_seq(a.seq, a.d_seq), sl = seq & 1, b = blockIdx.x;
    const int n4 = a.n / 4, ch = (n4 + (int) gridDim.x - 1) / (int) gridDim.x, lo = b * ch, hi = min(n4, lo + ch);
#pragma unroll
    for (int s = 0; s < K; ++s) {
        if (s) __syncthreads();
        cn_stage(a.x, cn_data(a.out[s], a.slot_bytes, sl), cn_data(a.inb[s], a.slot_bytes, sl), lo, hi, 4 * n4, a.n,
                 cn_flag(a.out[s], a.slot_bytes, sl, b), cn_flag(a.inb[s], a.slot_bytes, sl, b), seq, a.w);
    }
}

// the same with fp16 inputs: stage 0 sends halves, the later ones the fp32 partial sums. A block keeps its share (in units of 8) through
// all stages, so it only reads partial sums that it wrote itself
template <int K>
__global__ void __launch_bounds__(CN_BS) k_cn_bfly_h(BflyArgs<K> a) {
    const int seq = cn_seq(a.seq, a.d_seq), sl = seq & 1, b = blockIdx.x, tid = threadIdx.x;
    const int n8 = a.n / 8, ch = (n8 + (int) gridDim.x - 1) / (int) gridDim.x, lo = b * ch, hi = min(n8, lo + ch), t0 = 8 * n8;
    const bool tail = b == 0 && tid < a.n - t0;
    const __half * h = (const __half *) a.in;
    {
        char * out = cn_data(a.out[0], a.slot_bytes, sl);
        const char * in = cn_data(a.inb[0], a.slot_bytes, sl);
        for (int i = lo + tid; i < hi; i += CN_BS) ((uint4 *) out)[i] = ((const uint4 *) h)[i];
        if (tail) ((__half *) out)[t0 + tid] = h[t0 + tid];
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            cn_raise(cn_flag(a.out[0], a.slot_bytes, sl, b), seq);
            cn_spin(cn_flag(a.inb[0], a.slot_bytes, sl, b), seq, seq, a.w);
        }
        __syncthreads();
        __threadfence_system();
        for (int i = lo + tid; i < hi; i += CN_BS) {
            float4 p0, p1, q0, q1;
            cn_widen(((const uint4 *) h)[i], p0, p1);
            cn_widen(((const uint4 *) in)[i], q0, q1);
            ((float4 *) a.x)[2 * i] = cn_add(p0, q0);
            ((float4 *) a.x)[2 * i + 1] = cn_add(p1, q1);
        }
        if (tail) a.x[t0 + tid] = __half2float(h[t0 + tid]) + __half2float(((const __half *) in)[t0 + tid]);
    }
#pragma unroll
    for (int s = 1; s < K; ++s) {
        __syncthreads();
        cn_stage(a.x, cn_data(a.out[s], a.slot_bytes, sl), cn_data(a.inb[s], a.slot_bytes, sl), 2 * lo, 2 * hi, t0, a.n,
                 cn_flag(a.out[s], a.slot_bytes, sl, b), cn_flag(a.inb[s], a.slot_bytes, sl, b), seq, a.w);
    }
}

template <int N> struct GatherArgs {
    const void * in;
    float * x;
    char * out[N], * inb[N];   // [peer]: the peer's mailbox from this rank, this rank's from the peer (null at this rank)
    size_t slot_bytes;
    const int * d_seq;
    CnWait w;
    int n, rank;
    uint32_t seq;
};

// any N: write to every peer, wait for every peer, add in rank order. F16: the inputs are halves
template <int N, bool F16>
__global__ void __launch_bounds__(CN_BS) k_cn_gather(GatherArgs<N> a) {
    const int seq = cn_seq(a.seq, a.d_seq), sl = seq & 1, b = blockIdx.x, tid = threadIdx.x;
    constexpr int U = F16 ? 8 : 4;   // elements in 16 bytes
    const int nu = a.n / U, ch = (nu + (int) gridDim.x - 1) / (int) gridDim.x, lo = b * ch, hi = min(nu, lo + ch), t0 = U * nu;
    const bool tail = b == 0 && tid < a.n - t0;
#pragma unroll
    for (int p = 0; p < N; ++p) {
        if (p == a.rank) continue;
        char * out = cn_data(a.out[p], a.slot_bytes, sl);
        for (int i = lo + tid; i < hi; i += CN_BS) ((uint4 *) out)[i] = ((const uint4 *) a.in)[i];
        if (tail) {
            if constexpr (F16) ((__half *) out)[t0 + tid] = ((const __half *) a.in)[t0 + tid];
            else ((float *) out)[t0 + tid] = ((const float *) a.in)[t0 + tid];
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
#pragma unroll
        for (int p = 0; p < N; ++p)
            if (p != a.rank) *(volatile int *) cn_flag(a.out[p], a.slot_bytes, sl, b) = seq;
        __threadfence_system();
#pragma unroll
        for (int p = 0; p < N; ++p)
            if (p != a.rank) cn_spin(cn_flag(a.inb[p], a.slot_bytes, sl, b), seq, seq, a.w);
    }
    __syncthreads();
    __threadfence_system();
    for (int i = lo + tid; i < hi; i += CN_BS) {
        float4 s0, s1;
#pragma unroll
        for (int p = 0; p < N; ++p) {
            const char * src = p == a.rank ? (const char *) a.in : cn_data(a.inb[p], a.slot_bytes, sl);
            if constexpr (F16) {
                float4 v0, v1;
                cn_widen(((const uint4 *) src)[i], v0, v1);
                s0 = p ? cn_add(s0, v0) : v0;
                s1 = p ? cn_add(s1, v1) : v1;
            } else {
                const float4 v = ((const float4 *) src)[i];
                s0 = p ? cn_add(s0, v) : v;
            }
        }
        if constexpr (F16) { ((float4 *) a.x)[2 * i] = s0; ((float4 *) a.x)[2 * i + 1] = s1; }
        else ((float4 *) a.x)[i] = s0;
    }
    if (tail) {
        float s = 0.0f;
#pragma unroll
        for (int p = 0; p < N; ++p) {
            const char * src = p == a.rank ? (const char *) a.in : cn_data(a.inb[p], a.slot_bytes, sl);
            float v;
            if constexpr (F16) v = __half2float(((const __half *) src)[t0 + tid]);
            else v = ((const float *) src)[t0 + tid];
            s = p ? s + v : v;
        }
        a.x[t0 + tid] = s;
    }
}

struct P2pArgs {
    float * x;
    char * box;
    int * ack, * cnt;   // cnt: recv only
    size_t slot_bytes;
    const int * d_seq;
    CnWait w;
    int n;
    uint32_t seq;
};

// a sender does not wait for its reader as an all-reduce does, so it asks first whether the slot is free: number seq - 2 all read
__global__ void __launch_bounds__(CN_BS) k_cn_send(P2pArgs a) {
    const int seq = cn_seq(a.seq, a.d_seq), sl = seq & 1, b = blockIdx.x, tid = threadIdx.x;
    const int n4 = a.n / 4, ch = (n4 + (int) gridDim.x - 1) / (int) gridDim.x, lo = b * ch, hi = min(n4, lo + ch);
    float * out = (float *) cn_data(a.box, a.slot_bytes, sl);
    if (tid == 0) cn_spin(a.ack, (int) ((uint32_t) seq - 2u), seq, a.w);
    __syncthreads();
    for (int i = lo + tid; i < hi; i += CN_BS) ((float4 *) out)[i] = ((const float4 *) a.x)[i];
    if (b == 0 && tid < a.n - 4 * n4) out[4 * n4 + tid] = a.x[4 * n4 + tid];
    __threadfence_system();
    __syncthreads();
    if (tid == 0) cn_raise(cn_flag(a.box, a.slot_bytes, sl, b), seq);
}

__global__ void __launch_bounds__(CN_BS) k_cn_recv(P2pArgs a) {
    const int seq = cn_seq(a.seq, a.d_seq), sl = seq & 1, b = blockIdx.x, tid = threadIdx.x;
    const int n4 = a.n / 4, ch = (n4 + (int) gridDim.x - 1) / (int) gridDim.x, lo = b * ch, hi = min(n4, lo + ch);
    const float * in = (const float *) cn_data(a.box, a.slot_bytes, sl);
    if (tid == 0) cn_spin(cn_flag(a.box, a.slot_bytes, sl, b), seq, seq, a.w);
    __syncthreads();
    __threadfence_system();
    for (int i = lo + tid; i < hi; i += CN_BS) ((float4 *) a.x)[i] = ((const float4 *) in)[i];
    if (b == 0 && tid < a.n - 4 * n4) a.x[4 * n4 + tid] = in[4 * n4 + tid];
    __threadfence_system();   // the reads are done before this block counts itself
    __syncthreads();
    // one ack a call, by its last block: the next call may have another n, so other blocks over the same bytes
    if (tid == 0 && atomicAdd(a.cnt, 1) == (int) gridDim.x - 1) {
        *(volatile int *) a.cnt = 0;
        __threadfence_system();
        cn_raise(a.ack, seq);
    }
}

__global__ void k_cn_set(int * p, int v) { *p = v; }

constexpr uint32_t PROBE_MAGIC1 = 0x5A3C1901u;
constexpr uint32_t PROBE_MAGIC2 = 0x5A3C1902u;
constexpr int PROBE_FLAG1_SEQ = 0x13572468;
constexpr int PROBE_FLAG2_SEQ = 0x24681357;

__device__ __forceinline__ uint32_t probe_word(uint32_t base, int i, int dw, int dr) {
    return base ^ ((uint32_t) (i + 1) * 0x9e3779b1u) ^ ((uint32_t) dw << 16) ^ ((uint32_t) dr << 8);
}

__global__ void __launch_bounds__(64) k_probe_zero(uint32_t * buf) {
    buf[threadIdx.x] = 0u;
    __threadfence_system();
}

__global__ void __launch_bounds__(64) k_probe_write(uint32_t * buf, int dw, int dr) {
    const int tid = threadIdx.x;
    if (tid < 4) buf[tid] = probe_word(PROBE_MAGIC1, tid, dw, dr);
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        *(volatile int *) (buf + 16) = PROBE_FLAG1_SEQ;
        __threadfence_system();
    }
    if (tid < 4) buf[32 + tid] = probe_word(PROBE_MAGIC2, tid, dw, dr);
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store((int *) (buf + 48), PROBE_FLAG2_SEQ, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ void __launch_bounds__(64) k_probe_read(const uint32_t * buf, int dw, int dr, unsigned long long limit,
                                                   int * out_code, unsigned long long * out_ticks) {
    const int tid = threadIdx.x;
    __shared__ int fail;
    unsigned long long t0 = 0;
    if (tid == 0) {
        fail = 0;
        t0 = wall_clock64();
        const volatile int * f1 = (const volatile int *) (buf + 16);
        while (*f1 != PROBE_FLAG1_SEQ) {
            __builtin_amdgcn_s_sleep(2);
            if (wall_clock64() - t0 > limit) { fail = 1; break; }
        }
    }
    __syncthreads();
    if (fail) {
        if (tid == 0) { *out_code = fail; *out_ticks = wall_clock64() - t0; }
        return;
    }
    __threadfence_system();
    int bad1 = 0;
    if (tid < 4 && buf[tid] != probe_word(PROBE_MAGIC1, tid, dw, dr)) bad1 = 1;
    const unsigned long long m1 = __ballot(bad1);
    if (m1) {
        if (tid == 0) { *out_code = 2; *out_ticks = wall_clock64() - t0; }
        return;
    }
    __syncthreads();
    if (tid == 0) {
        const unsigned long long t1 = wall_clock64();
        while (__hip_atomic_load((const int *) (buf + 48), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != PROBE_FLAG2_SEQ) {
            __builtin_amdgcn_s_sleep(2);
            if (wall_clock64() - t1 > limit) { fail = 3; break; }
        }
    }
    __syncthreads();
    if (fail) {
        if (tid == 0) { *out_code = fail; *out_ticks = wall_clock64() - t0; }
        return;
    }
    __threadfence_system();
    int bad2 = 0;
    if (tid < 4 && buf[32 + tid] != probe_word(PROBE_MAGIC2, tid, dw, dr)) bad2 = 1;
    const unsigned long long m2 = __ballot(bad2);
    if (tid == 0) {
        *out_code = m2 ? 4 : 0;
        *out_ticks = wall_clock64() - t0;
    }
}

float cn_h2f(uint16_t h) {   // the CPU side: exact, subnormals too
    const uint32_t s = (uint32_t) (h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 31) u = s | 0x7f800000u | m << 13;
    else if (e) u = s | (e + 112) << 23 | m << 13;
    else { const float f = (float) m * 0x1p-24f; memcpy(&u, &f, 4); u |= s; }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

bool cn_capturing(hipStream_t st) {
    hipStreamCaptureStatus c = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(st, &c) != hipSuccess) { (void) hipGetLastError(); return false; }
    return c != hipStreamCaptureStatusNone;
}

constexpr unsigned CN_HOST = hipHostMallocCoherent | hipHostMallocPortable | hipHostMallocMapped;

struct DevGuard {   // puts the calling thread's device back
    int prev = 0;
    DevGuard() { G9_CK(hipGetDevice(&prev)); }
    ~DevGuard() { (void) hipSetDevice(prev); }
};

} // namespace

LinkProbeResult probe_gpu_link(int dev_w, int dev_r, void * w_buf, void * r_buf, size_t bytes, int timeout_ms) {
    LinkProbeResult res;
    if (bytes < 256 || !w_buf || !r_buf) {
        res.code = -1;
        res.detail = "probe buffer too small or null";
        return res;
    }
    if (timeout_ms <= 0) timeout_ms = 2000;
    DevGuard g;
    hipStream_t sw = nullptr, sr = nullptr;
    int * d_code = nullptr;
    unsigned long long * d_ticks = nullptr;
    auto cleanup = [&] {
        if (sr) { (void) hipSetDevice(dev_r); (void) hipStreamDestroy(sr); }
        if (sw) { (void) hipSetDevice(dev_w); (void) hipStreamDestroy(sw); }
        if (d_code) { (void) hipSetDevice(dev_r); (void) hipFree(d_code); }
        if (d_ticks) { (void) hipSetDevice(dev_r); (void) hipFree(d_ticks); }
        (void) hipGetLastError();
    };
    auto fail_hip = [&](const char * what, hipError_t e) {
        res.ok = false;
        res.code = -1;
        res.detail = std::string(what) + ": " + hipGetErrorString(e);
        cleanup();
        return res;
    };

    hipError_t e = hipSetDevice(dev_w);
    if (e != hipSuccess) return fail_hip("hipSetDevice(writer)", e);
    e = hipStreamCreateWithFlags(&sw, hipStreamNonBlocking);
    if (e != hipSuccess) return fail_hip("hipStreamCreate(writer)", e);

    e = hipSetDevice(dev_r);
    if (e != hipSuccess) return fail_hip("hipSetDevice(reader)", e);
    e = hipStreamCreateWithFlags(&sr, hipStreamNonBlocking);
    if (e != hipSuccess) return fail_hip("hipStreamCreate(reader)", e);
    e = hipMalloc((void **) &d_code, sizeof(int));
    if (e != hipSuccess) return fail_hip("hipMalloc(code)", e);
    e = hipMalloc((void **) &d_ticks, sizeof(unsigned long long));
    if (e != hipSuccess) return fail_hip("hipMalloc(ticks)", e);

    int khz = 0;
    if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev_r) != hipSuccess || khz <= 0) {
        (void) hipGetLastError();
        khz = 100000;
    }
    const unsigned long long lim = (unsigned long long) khz * (unsigned long long) timeout_ms;

    // Zero the 256-byte probe region before starting and ensure visibility on dev_r.
    k_probe_zero<<<1, 64, 0, sr>>>((uint32_t *) r_buf);
    e = hipGetLastError();
    if (e != hipSuccess) return fail_hip("k_probe_zero(pre)", e);
    e = hipStreamSynchronize(sr);
    if (e != hipSuccess) return fail_hip("hipStreamSynchronize(pre)", e);

    // Launch reader on dev_r and writer on dev_w concurrently.
    k_probe_read<<<1, 64, 0, sr>>>((const uint32_t *) r_buf, dev_w, dev_r, lim, d_code, d_ticks);
    e = hipGetLastError();
    if (e != hipSuccess) return fail_hip("k_probe_read", e);

    e = hipSetDevice(dev_w);
    if (e != hipSuccess) return fail_hip("hipSetDevice(writer launch)", e);
    k_probe_write<<<1, 64, 0, sw>>>((uint32_t *) w_buf, dev_w, dev_r);
    e = hipGetLastError();
    if (e != hipSuccess) return fail_hip("k_probe_write", e);

    e = hipStreamSynchronize(sw);
    if (e != hipSuccess) return fail_hip("hipStreamSynchronize(writer)", e);
    e = hipSetDevice(dev_r);
    if (e != hipSuccess) return fail_hip("hipSetDevice(reader sync)", e);
    e = hipStreamSynchronize(sr);
    if (e != hipSuccess) return fail_hip("hipStreamSynchronize(reader)", e);

    int h_code = -1;
    unsigned long long h_ticks = 0;
    e = hipMemcpy(&h_code, d_code, sizeof(int), hipMemcpyDeviceToHost);
    if (e != hipSuccess) return fail_hip("hipMemcpy(code)", e);
    e = hipMemcpy(&h_ticks, d_ticks, sizeof(unsigned long long), hipMemcpyDeviceToHost);
    if (e != hipSuccess) return fail_hip("hipMemcpy(ticks)", e);

    // Restore the 256-byte region back to zeros so the caller's freshly-allocated mailbox is clean.
    k_probe_zero<<<1, 64, 0, sr>>>((uint32_t *) r_buf);
    (void) hipStreamSynchronize(sr);
    (void) hipGetLastError();

    cleanup();
    res.code = h_code;
    res.us = (double) h_ticks * 1000.0 / (double) khz;
    res.ok = h_code == 0;
    if (!res.ok) {
        switch (h_code) {
            case 1: res.detail = "volatile flag timed out after " + std::to_string(timeout_ms) + " ms"; break;
            case 2: res.detail = "volatile payload word mismatch"; break;
            case 3: res.detail = "system-scope acquire flag timed out after " + std::to_string(timeout_ms) + " ms"; break;
            case 4: res.detail = "system-scope payload word mismatch"; break;
            default: res.detail = "unexpected probe code " + std::to_string(h_code); break;
        }
    }
    return res;
}

CommN::CommN(const std::vector<int> & devs, size_t max_floats, int p2p_mode) : n_((int) devs.size()), devs_(devs), max_floats_(max_floats) {
    if (n_ < 1 || n_ > G9_MAX_CARDS) throw std::runtime_error("CommN: 1 .. 8 ranks");
    if (max_floats < 1 || max_floats > (size_t) 1 << 30) throw std::runtime_error("CommN: max_floats out of range");
    int nd = 0;
    G9_CK(hipGetDeviceCount(&nd));
    for (int d : devs_) if (d < 0 || d >= nd) throw std::runtime_error("CommN: no card " + std::to_string(d));
    const char * e = getenv("G9_COMM_HOST_SYNC");
    host_sync_ = e && atoi(e) != 0;
    for (int r = 0; r < n_; ++r) for (int q = 0; q < r; ++q) if (devs_[r] == devs_[q]) host_sync_ = true;
    if ((e = getenv("G9_COMM_TIMEOUT_MS")) && atoll(e) > 0) timeout_ms_ = atoll(e);
    if (p2p_mode < 0) p2p_mode = (e = getenv("G9_RS_P2P")) && *e ? atoi(e) : 2;
    butterfly_ = (n_ & (n_ - 1)) == 0;
    slot_bytes_ = (max_floats_ * 4 + 1023) & ~(size_t) 1023;

    DevGuard g;
    G9_CK(hipHostMalloc((void **) &err_, (size_t) G9_MAX_CARDS * CN_FS * 4, CN_HOST));
    memset(err_, 0, (size_t) G9_MAX_CARDS * CN_FS * 4);
    if (host_sync_) {
        for (int r = 0; r < n_; ++r) G9_CK(hipHostMalloc((void **) &hin_[r], slot_bytes_, CN_HOST));
        G9_CK(hipHostMalloc((void **) &hsum_, slot_bytes_, CN_HOST));
        return;
    }
    for (int r = 0; r < n_; ++r) {
        G9_CK(hipSetDevice(devs_[r]));
        G9_CK(hipHostGetDevicePointer((void **) &derr_[r], err_ + r * CN_FS, 0));
        int khz = 0;
        G9_CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, devs_[r]));
        limit_[r] = (unsigned long long) (khz > 0 ? khz : 100000) * (unsigned long long) timeout_ms_;
    }
    if (p2p_mode > 0) {
        for (int w = 0; w < n_; ++w)
            for (int r = 0; r < n_; ++r) {
                int can = 0;
                if (w == r || hipDeviceCanAccessPeer(&can, devs_[w], devs_[r]) != hipSuccess) { (void) hipGetLastError(); can = 0; }
                peer_[w][r] = can != 0;
            }
        if (p2p_mode == 1)
            for (int w = 0; w < n_; ++w) for (int r = w + 1; r < n_; ++r) if (peer_[r][w]) peer_[w][r] = false;
        for (int w = 0; w < n_; ++w)
            for (int r = 0; r < n_; ++r) {
                if (!peer_[w][r]) continue;
                G9_CK(hipSetDevice(devs_[w]));
                const hipError_t pe = hipDeviceEnablePeerAccess(devs_[r], 0);
                (void) hipGetLastError();
                if (pe == hipSuccess || pe == hipErrorPeerAccessAlreadyEnabled) continue;
                fprintf(stderr, "g9: CommN: card %d refused peer access to card %d (%s): rank %d -> %d through host memory\n", devs_[w], devs_[r],
                        hipGetErrorString(pe), w, r);
                peer_[w][r] = false;
            }
    }
    int np = 0, nbox = 0;
    try {
        for (int w = 0; w < n_; ++w)
            for (int r = 0; r < n_; ++r) {
                const int x = w ^ r;
                if (w == r || (butterfly_ && (x & (x - 1)))) continue;   // butterfly: only the partners rank ^ (1 << s)
                box_[w][r] = make_box(w, r, 2 * slot_bytes_ + CN_FLAG_BYTES);
                ++nbox;
                np += box_[w][r].owner >= 0;
            }
    } catch (...) {
        release();
        throw;
    }
    if (nbox) fprintf(stderr, "g9: CommN: %d ranks, %s all-reduce, %d of %d mailboxes in the reader's VRAM, the rest in host memory (%.1f MiB each)\n", n_,
                      butterfly_ ? "butterfly" : "gather", np, nbox, (2 * slot_bytes_ + CN_FLAG_BYTES) / 1048576.0);
}

void CommN::release() {
    int prev = 0;
    (void) hipGetDevice(&prev);
    for (int w = 0; w < G9_MAX_CARDS; ++w)
        for (int r = 0; r < G9_MAX_CARDS; ++r) {
            free_box(box_[w][r]);
            Channel & c = chan_[w][r];
            free_box(c.data);
            free_box(c.ack);
            if (c.cnt.p) { (void) hipSetDevice(devs_[r]); c.cnt.release(); }
        }
    for (float * & p : hin_) if (p) { (void) hipHostFree(p); p = nullptr; }
    if (hsum_) { (void) hipHostFree(hsum_); hsum_ = nullptr; }
    if (err_) { (void) hipHostFree(err_); err_ = nullptr; }
    (void) hipSetDevice(prev);
}

CommN::~CommN() { release(); }

// zeroes card memory on a stream of its own: a sync of the whole card would wait for kernels that wait for another rank
void CommN::clear(int dev, void * p, size_t bytes) {
    G9_CK(hipSetDevice(dev));
    hipStream_t s = nullptr;
    G9_CK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    G9_CK(hipMemsetAsync(p, 0, bytes, s));
    G9_CK(hipStreamSynchronize(s));
    G9_CK(hipStreamDestroy(s));
}

CommN::Box CommN::make_box(int w, int r, size_t bytes) {
    Box b;
    if (peer_[w][r]) {
        G9_CK(hipSetDevice(devs_[r]));
        void * p = nullptr;
#ifdef hipDeviceMallocUncached
        if (hipExtMallocWithFlags(&p, bytes, hipDeviceMallocUncached) != hipSuccess) { (void) hipGetLastError(); p = nullptr; }
#endif
        if (!p && hipExtMallocWithFlags(&p, bytes, hipDeviceMallocFinegrained) != hipSuccess) { (void) hipGetLastError(); p = nullptr; }
        if (p) {
            clear(devs_[r], p, bytes);
            if (devs_[w] != devs_[r] && bytes >= 256 && ts_probe_enabled()) {
                const LinkProbeResult pr = probe_gpu_link(devs_[w], devs_[r], p, p, bytes);
                if (!pr.ok) {
                    fprintf(stderr, "g9: CommN: P2P startup probe failed for rank %d -> %d (card %d -> card %d): %s — falling back to host memory\n",
                            w, r, devs_[w], devs_[r], pr.detail.c_str());
                    (void) hipSetDevice(devs_[r]);
                    (void) hipFree(p);
                    peer_[w][r] = false;
                    p = nullptr;
                }
            }
            if (p) {
                b.mem = p; b.owner = devs_[r];
                b.w = b.r = (char *) p;   // the writer maps the holder's memory at the holder's addresses
                return b;
            }
        } else {
            fprintf(stderr, "g9: CommN: no uncached / fine-grained memory on card %d (%.1f MiB): rank %d -> %d through host memory\n", devs_[r],
                    bytes / 1048576.0, w, r);
        }
    }
    G9_CK(hipHostMalloc(&b.mem, bytes, CN_HOST));
    memset(b.mem, 0, bytes);
    if (host_sync_) { b.w = b.r = (char *) b.mem; return b; }   // only the CPU looks inside
    G9_CK(hipSetDevice(devs_[w]));
    G9_CK(hipHostGetDevicePointer((void **) &b.w, b.mem, 0));
    G9_CK(hipSetDevice(devs_[r]));
    G9_CK(hipHostGetDevicePointer((void **) &b.r, b.mem, 0));
    if (devs_[w] != devs_[r] && bytes >= 256 && ts_probe_enabled()) {
        const LinkProbeResult pr = probe_gpu_link(devs_[w], devs_[r], b.w, b.r, bytes);
        if (!pr.ok) {
            free_box(b);
            throw std::runtime_error(ts_host_probe_error(devs_[w], devs_[r], pr.detail));
        }
    }
    return b;
}

void CommN::free_box(Box & b) {
    if (!b.mem) return;
    if (b.owner >= 0) { (void) hipSetDevice(b.owner); (void) hipFree(b.mem); }
    else (void) hipHostFree(b.mem);
    b = Box{};
}

void CommN::check_args(int rank, int peer, hipStream_t st, int n) const {
    if (rank < 0 || rank >= n_ || peer < 0 || peer >= n_) throw std::runtime_error("CommN: no such rank");
    if (n < 0 || (size_t) n > max_floats_) throw std::runtime_error("CommN: " + std::to_string(n) + " elements, made for " + std::to_string(max_floats_));
    if (host_sync_ && cn_capturing(st)) throw std::runtime_error("CommN: host-sync mode cannot be recorded into a graph (graph_safe())");
}

int CommN::check_err() const {
    for (int r = 0; r < n_; ++r)
        if (const int e = __atomic_load_n(err_ + r * CN_FS, __ATOMIC_ACQUIRE)) return e;
    return 0;
}

void CommN::set_seq(hipStream_t st, int * d_seq, uint32_t v) { k_cn_set<<<1, 1, 0, st>>>(d_seq, (int) v); }

// ---- all-reduce

void CommN::allreduce_f32(int rank, hipStream_t st, float * x, int n, uint32_t seq, const int * d_seq) {
    check_args(rank, rank, st, n);
    if (n == 0 || n_ == 1) return;
    if (host_sync_) { host_reduce(rank, st, x, false, x, n, seq); return; }
    const CnWait w{derr_[rank], limit_[rank]};
    const int nb = cn_blocks(n);
    auto bfly = [&](auto k) {
        constexpr int K = decltype(k)::value;
        BflyArgs<K> a{};
        a.in = x; a.x = x; a.slot_bytes = slot_bytes_; a.d_seq = d_seq; a.w = w; a.n = n; a.seq = seq;
        for (int s = 0; s < K; ++s) { const int p = rank ^ (1 << s); a.out[s] = box_[rank][p].w; a.inb[s] = box_[p][rank].r; }
        k_cn_bfly<K><<<nb, CN_BS, 0, st>>>(a);
    };
    auto gather = [&](auto k) {
        constexpr int N = decltype(k)::value;
        GatherArgs<N> a{};
        a.in = x; a.x = x; a.slot_bytes = slot_bytes_; a.d_seq = d_seq; a.w = w; a.n = n; a.rank = rank; a.seq = seq;
        for (int p = 0; p < N; ++p) { a.out[p] = box_[rank][p].w; a.inb[p] = box_[p][rank].r; }
        k_cn_gather<N, false><<<nb, CN_BS, 0, st>>>(a);
    };
    switch (n_) {
        case 2: bfly(std::integral_constant<int, 1>()); break;
        case 4: bfly(std::integral_constant<int, 2>()); break;
        case 8: bfly(std::integral_constant<int, 3>()); break;
        case 3: gather(std::integral_constant<int, 3>()); break;
        case 5: gather(std::integral_constant<int, 5>()); break;
        case 6: gather(std::integral_constant<int, 6>()); break;
        case 7: gather(std::integral_constant<int, 7>()); break;
    }
}

void CommN::allreduce_f16(int rank, hipStream_t st, const __half * x_in, float * x_out, int n, uint32_t seq, const int * d_seq) {
    check_args(rank, rank, st, n);
    if (n == 0) return;
    if (host_sync_) { host_reduce(rank, st, x_in, true, x_out, n, seq); return; }
    const CnWait w{derr_[rank], limit_[rank]};
    const int nb = cn_blocks(n);
    auto bfly = [&](auto k) {
        constexpr int K = decltype(k)::value;
        BflyArgs<K> a{};
        a.in = x_in; a.x = x_out; a.slot_bytes = slot_bytes_; a.d_seq = d_seq; a.w = w; a.n = n; a.seq = seq;
        for (int s = 0; s < K; ++s) { const int p = rank ^ (1 << s); a.out[s] = box_[rank][p].w; a.inb[s] = box_[p][rank].r; }
        k_cn_bfly_h<K><<<nb, CN_BS, 0, st>>>(a);
    };
    auto gather = [&](auto k) {
        constexpr int N = decltype(k)::value;
        GatherArgs<N> a{};
        a.in = x_in; a.x = x_out; a.slot_bytes = slot_bytes_; a.d_seq = d_seq; a.w = w; a.n = n; a.rank = rank; a.seq = seq;
        for (int p = 0; p < N; ++p) { a.out[p] = box_[rank][p].w; a.inb[p] = box_[p][rank].r; }
        k_cn_gather<N, true><<<nb, CN_BS, 0, st>>>(a);
    };
    switch (n_) {
        case 1: gather(std::integral_constant<int, 1>()); break;   // only widens
        case 2: bfly(std::integral_constant<int, 1>()); break;
        case 4: bfly(std::integral_constant<int, 2>()); break;
        case 8: bfly(std::integral_constant<int, 3>()); break;
        case 3: gather(std::integral_constant<int, 3>()); break;
        case 5: gather(std::integral_constant<int, 5>()); break;
        case 6: gather(std::integral_constant<int, 6>()); break;
        case 7: gather(std::integral_constant<int, 7>()); break;
    }
}

// ---- send / recv

void CommN::open_channel(int src, int dst) {
    if (src < 0 || src >= n_ || dst < 0 || dst >= n_ || src == dst) throw std::runtime_error("CommN: no such channel");
    std::lock_guard<std::mutex> l(chan_m_);
    Channel & c = chan_[src][dst];
    if (c.open) return;
    DevGuard g;
    c.data = make_box(src, dst, 2 * slot_bytes_ + CN_FLAG_BYTES);
    c.ack = make_box(dst, src, 64);
    if (!host_sync_) {
        G9_CK(hipSetDevice(devs_[dst]));
        c.cnt.alloc(4);
        clear(devs_[dst], c.cnt.p, 4);
    }
    c.open = true;
}

CommN::Channel & CommN::channel(int src, int dst, hipStream_t st) {
    if (src == dst) throw std::runtime_error("CommN: a send to itself");
    Channel & c = chan_[src][dst];
    bool open;
    { std::lock_guard<std::mutex> l(chan_m_); open = c.open; }
    if (!open) {
        if (cn_capturing(st)) throw std::runtime_error("CommN: open_channel() before recording a send or recv");
        open_channel(src, dst);
    }
    return c;
}

void CommN::send_f32(int src, int dst, hipStream_t st, const float * x, int n, uint32_t seq, const int * d_seq) {
    check_args(src, dst, st, n);
    if (n == 0) return;
    Channel & c = channel(src, dst, st);
    if (host_sync_) {
        if (!host_wait((const int *) c.ack.r, seq - 2, src, seq)) return;
        char * p = c.data.w + (seq & 1) * slot_bytes_;
        G9_CK(hipMemcpyAsync(p, x, (size_t) n * 4, hipMemcpyDeviceToHost, st));
        G9_CK(hipStreamSynchronize(st));
        __atomic_store_n((int *) (c.data.w + 2 * slot_bytes_) + (seq & 1) * CN_NB * CN_FS, (int) seq, __ATOMIC_RELEASE);
        return;
    }
    const P2pArgs a{(float *) x, c.data.w, (int *) c.ack.r, nullptr, slot_bytes_, d_seq, {derr_[src], limit_[src]}, n, seq};
    k_cn_send<<<cn_blocks(n), CN_BS, 0, st>>>(a);
}

void CommN::recv_f32(int src, int dst, hipStream_t st, float * x, int n, uint32_t seq, const int * d_seq) {
    check_args(src, dst, st, n);
    if (n == 0) return;
    Channel & c = channel(src, dst, st);
    if (host_sync_) {
        if (!host_wait((const int *) (c.data.r + 2 * slot_bytes_) + (seq & 1) * CN_NB * CN_FS, seq, dst, seq)) return;
        G9_CK(hipMemcpyAsync(x, c.data.r + (seq & 1) * slot_bytes_, (size_t) n * 4, hipMemcpyHostToDevice, st));
        G9_CK(hipStreamSynchronize(st));
        __atomic_store_n((int *) c.ack.w, (int) seq, __ATOMIC_RELEASE);
        return;
    }
    const P2pArgs a{x, c.data.r, (int *) c.ack.w, c.cnt.as<int>(), slot_bytes_, d_seq, {derr_[dst], limit_[dst]}, n, seq};
    k_cn_recv<<<cn_blocks(n), CN_BS, 0, st>>>(a);
}

// ---- host-sync mode

void CommN::fail(int rank, uint32_t seq) {
    broken_.store(true);
    __atomic_store_n(err_ + rank * CN_FS, cn_code((int) seq), __ATOMIC_RELEASE);
}

// all ranks' threads meet here. After one has given up, nobody waits again
bool CommN::barrier(int rank, uint32_t seq) {
    const uint32_t gen = bar_gen_.load();
    if (bar_cnt_.fetch_add(1) + 1 == n_) {
        bar_cnt_.store(0);
        bar_gen_.fetch_add(1);
        return !broken_.load();
    }
    const auto t0 = std::chrono::steady_clock::now();
    while (bar_gen_.load() == gen) {
        if (broken_.load()) return false;
        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(timeout_ms_)) { fail(rank, seq); return false; }
        std::this_thread::yield();
    }
    return !broken_.load();
}

bool CommN::host_wait(const int * flag, uint32_t seq, int rank, uint32_t err_seq) {
    const auto t0 = std::chrono::steady_clock::now();
    while (cn_behind(__atomic_load_n(flag, __ATOMIC_ACQUIRE), (int) seq)) {
        if (broken_.load()) return false;
        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(timeout_ms_)) { fail(rank, err_seq); return false; }
        std::this_thread::yield();
    }
    return true;
}

void CommN::host_reduce(int rank, hipStream_t st, const void * in, bool f16, float * out, int n, uint32_t seq) {
    G9_CK(hipMemcpyAsync(hin_[rank], in, (size_t) n * (f16 ? 2 : 4), hipMemcpyDeviceToHost, st));
    G9_CK(hipStreamSynchronize(st));
    hn_[rank] = f16 ? -n : n;
    hseq_[rank] = seq;
    if (!barrier(rank, seq)) return;
    // the cards would read old data or wait for ever; here the ranks can be compared
    if (hn_[rank] != hn_[0] || hseq_[rank] != hseq_[0]) {
        fprintf(stderr, "g9: CommN: rank %d came to all-reduce %u with %d elements, rank 0 to %u with %d (negative: fp16)\n", rank, seq, hn_[rank],
                hseq_[0], hn_[0]);
        fail(rank, seq);
    }
    // each thread adds its share of the elements, in the order of the GPU path
    const int lo = (int) ((int64_t) n * rank / n_), hi = (int) ((int64_t) n * (rank + 1) / n_);
    for (int i = lo; i < hi; ++i) {
        float v[G9_MAX_CARDS];
        for (int r = 0; r < n_; ++r) v[r] = f16 ? cn_h2f(((const uint16_t *) hin_[r])[i]) : hin_[r][i];
        if (butterfly_) { for (int d = 1; d < n_; d *= 2) for (int r = 0; r < n_; r += 2 * d) v[r] = v[r] + v[r + d]; }
        else for (int r = 1; r < n_; ++r) v[0] = v[0] + v[r];
        hsum_[i] = v[0];
    }
    if (!barrier(rank, seq)) return;
    G9_CK(hipMemcpyAsync(out, hsum_, (size_t) n * 4, hipMemcpyHostToDevice, st));
    G9_CK(hipStreamSynchronize(st));   // hsum_ is written again only after every rank has come to the next one
}

} // namespace g9
