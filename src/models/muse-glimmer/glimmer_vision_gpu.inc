// The Muse Glimmer 1.5 vision tower on a card (included by glimmer.hip; reached through src/text/glimmer_vision.h's
// GlimmerVisionGpu, G9_VISION_GPU=1). The CPU encoder (glimmer_vision.cpp) is the reference and stays the one that resizes the
// picture, rounds its pixels as its own patch embedding does and resizes the position table; from the patches on this file does
// the same graph in fp32: the patch embedding (the same operands), the matmuls' inputs rounded to bf16 as there, sgemm with the
// bf16 weights expanded to fp32 matrix by matrix (0.1 ms each, exact), attention as softmax(Q K^T) V per head by two sgemms.
//   Why not fp16: the last layers amplify rounding (residual activations grow from 1e2 to 1e5). fp16 sums ended at an average
//   cosine of 0.92 - 0.97 against the CPU and rocBLAS's fp16-in fp32-sum kernels, which lose 2e-3 a feed-forward product on
//   gfx900 (sgemm: 6e-5), at 0.998; and neither was much faster (bench/verification/w12-track2.txt).
// Every buffer is row-major [token][dim]: the transposed forms that rocBLAS's fp16 kernels like cost 2x here, as a
// 4096-token image makes their strides 16 KB. The scores of such an image would have that stride too (a power of two: every row
// of a column in the same few HBM2 channels and L2 sets), so their rows are padded (score_ld).
// Weights: bf16 in the mmap'd file -> bf16 [K][N] by a kernel, -> fp32 where a matmul needs them (never fp16: its subnormals start
// at 6.1e-5 and it has nothing below 6e-8, bf16 has fp32's range). Resident when the card has the room (3.9 GB + G9_VISION_SPARE_MB),
// else streamed for every image: two layer slots in VRAM, the next layer copied while this one runs (G9_VISION_RESIDENT=0/1 forces it).
// Two cards (G9_VISION_DUAL, on when there is a second one: G9_TSPLIT=a,b): each takes whole windows, about half of the patches
// (glimmer_vision_split), and runs every layer for them. The windowed layers need nothing from the other card; before a global one the
// cards swap their keys and values (25 MB both ways for 4096 patches), and each attends from its own patches to all. The home card
// takes the other's finished rows and does the adapter. A picture of one window, or of fewer than 1024 patches, stays on the home card.

namespace {

// a matmul's input; R: rounded to bf16, as the CPU encoder does
template <bool R> __device__ __forceinline__ float glv_act(float v) {
    if (R) {
        union { float f; uint32_t u; } x;
        x.f = v;
        x.u = (x.u + (0x7fffu + ((x.u >> 16) & 1u))) & 0xffff0000u;   // to nearest, ties to even
        v = x.f;
    }
    return v;
}

// bf16 [N][K] -> bf16 dst[k][n0 + n], ld ldn; 16 x 16 tiles
__global__ __launch_bounds__(256) void k_glv_w(const uint16_t * __restrict__ s, uint16_t * __restrict__ d, int N, int K, int n0, int ldn) {
    const int n = blockIdx.x * 16 + (threadIdx.x & 15), k = blockIdx.y * 16 + (threadIdx.x >> 4);
    if (n >= N || k >= K) return;
    d[(int64_t) k * ldn + n0 + n] = s[(int64_t) n * K + k];
}

// one row a block: x (+= h + hb when h); LN(x) * w + b into y[t][d], or into x itself when y is null
template <bool R>
__global__ __launch_bounds__(256) void k_glv_res_ln(float * __restrict__ x, const float * __restrict__ h, const float * __restrict__ hb,
        const float * __restrict__ w, const float * __restrict__ b, float eps, float * __restrict__ y, int D) {
    __shared__ float red[8];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 63, wv = tid >> 6;
    float v[32];   // D <= 8192
    const int ne = (D + 255) / 256;
    float * xr = x + (int64_t) t * D;
    float s = 0;
    for (int i = 0; i < ne; ++i) {
        const int d = i * 256 + tid;
        if (d >= D) { v[i] = 0; continue; }
        v[i] = xr[d];
        if (h) { v[i] += h[(int64_t) t * D + d] + hb[d]; xr[d] = v[i]; }
        s += v[i];
    }
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
    if (lane == 0) red[wv] = s;
    __syncthreads();
    const float mean = (red[0] + red[1] + red[2] + red[3]) / D;
    __syncthreads();
    float q = 0;
    for (int i = 0; i < ne; ++i) if (i * 256 + tid < D) { const float c = v[i] - mean; q += c * c; }
    for (int o = 32; o > 0; o >>= 1) q += __shfl_xor(q, o, 64);
    if (lane == 0) red[4 + wv] = q;
    __syncthreads();
    const float sc = 1.0f / sqrtf((red[4] + red[5] + red[6] + red[7]) / D + eps);
    for (int i = 0; i < ne; ++i) {
        const int d = i * 256 + tid;
        if (d >= D) continue;
        const float o = (v[i] - mean) * sc * w[d] + b[d];
        if (y) y[(int64_t) t * D + d] = glv_act<R>(o); else xr[d] = o;
    }
}

// qkv[t][3 D] + biases -> per head q (scaled) / k (both 2D-rotated) / v, [head][t][HD] each. One token a block
__global__ __launch_bounds__(256) void k_glv_qkv(const float * __restrict__ qkv, const float * __restrict__ bq, const float * __restrict__ bk,
        const float * __restrict__ bv, const int * __restrict__ pw, const int * __restrict__ ph, const float2 * __restrict__ cs,
        float * __restrict__ q, float * __restrict__ k, float * __restrict__ v, float scale, int T, int D, int hd) {
    const int t = blockIdx.x, half = hd / 2, np = half / 2;
    for (int p = threadIdx.x; p < D / 2; p += 256) {   // a pair of adjacent dims
        const int e = 2 * p, h = e / hd, r = e - h * hd, hi = r >= half, i = (r - hi * half) / 2;
        const float2 c = cs[(int64_t) (hi ? ph[t] : pw[t]) * np + i];
        const int64_t src = (int64_t) t * 3 * D + e, dst = ((int64_t) h * T + t) * hd + r;
        const float q0 = qkv[src] + bq[e], q1 = qkv[src + 1] + bq[e + 1];
        const float k0 = qkv[src + D] + bk[e], k1 = qkv[src + D + 1] + bk[e + 1];
        q[dst] = (q0 * c.x - q1 * c.y) * scale; q[dst + 1] = (q0 * c.y + q1 * c.x) * scale;
        k[dst] = k0 * c.x - k1 * c.y;           k[dst + 1] = k0 * c.y + k1 * c.x;
        v[dst] = qkv[src + 2 * D] + bv[e]; v[dst + 1] = qkv[src + 2 * D + 1] + bv[e + 1];
    }
}

// a row's stride in the scores of S keys, floats: a multiple of 64 (256 bytes, the HBM2 channel interleave) gets 16 more
__host__ __device__ __forceinline__ int score_ld(int S) { return S % 64 == 0 ? S + 16 : S; }

// s[head][nq queries][key], rows ld apart -> its softmax over the S keys, in place; a block a query
__global__ __launch_bounds__(256) void k_glv_softmax(float * __restrict__ s, int nq, int S, int ld) {   // grid (nq, heads)
    __shared__ float red[8];
    const int tid = threadIdx.x, lane = tid & 63, wv = tid >> 6;
    float * r = s + ((int64_t) blockIdx.y * nq + blockIdx.x) * ld;
    float v[16], m = -3e30f, l = 0;   // S <= 4096 stays in registers
    const int ne = (S + 255) / 256;
    const bool keep = ne <= 16;
    for (int i = 0; i < ne; ++i) { const float x = i * 256 + tid < S ? r[i * 256 + tid] : -3e30f; if (keep) v[i] = x; m = fmaxf(m, x); }
    for (int o = 32; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 64));
    if (lane == 0) red[wv] = m;
    __syncthreads();
    m = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    for (int i = 0; i < ne; ++i) {
        const float x = keep ? v[i] : i * 256 + tid < S ? r[i * 256 + tid] : -3e30f, e = expf(x - m);
        if (keep) v[i] = e;
        l += e;
    }
    for (int o = 32; o > 0; o >>= 1) l += __shfl_xor(l, o, 64);
    if (lane == 0) red[4 + wv] = l;
    __syncthreads();
    const float inv = 1.0f / (red[4] + red[5] + red[6] + red[7]);
    for (int i = 0; i < ne; ++i) if (i * 256 + tid < S) r[i * 256 + tid] = (keep ? v[i] : expf(r[i * 256 + tid] - m)) * inv;
}

__device__ __forceinline__ float glv_gelu(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f)); }

// u[i] -> gelu(u[i] + b[i % N]), in place
template <bool R>
__global__ __launch_bounds__(256) void k_glv_gelu(float * __restrict__ u, const float * __restrict__ b, int T, int N) {   // grid (ceil(N / 256), T)
    const int n = blockIdx.x * 256 + threadIdx.x;
    if (n >= N) return;
    float * p = u + (int64_t) blockIdx.y * N + n;
    *p = glv_act<R>(glv_gelu(*p + (b ? b[n] : 0.0f)));
}

__global__ void k_glv_act(float * a, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x; i < n; i += (int64_t) gridDim.x * 256) a[i] = glv_act<true>(a[i]);
}

// bf16 -> fp32: the upper half of the float's bits, exact
__global__ void k_glv_b2f(const uint16_t * __restrict__ a, float * __restrict__ b, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x; i < n; i += (int64_t) gridDim.x * 256) b[i] = __uint_as_float((uint32_t) a[i] << 16);
}

// im2col: c[i][frame][channel][ky][kx] of patch perm[i] = (py, px); f0, f1 [3][H][W], W = gw * P. One patch a block
__global__ __launch_bounds__(256) void k_glv_patches(const float * __restrict__ f0, const float * __restrict__ f1, const int * __restrict__ perm,
        float * __restrict__ c, int P, int gw, int64_t plane) {   // plane: W * H
    const int i = blockIdx.x, t = perm[i], px = t % gw, py = t / gw, pp = P * P, K = 6 * pp;
    for (int e = threadIdx.x; e < K; e += 256) {
        const int ch = e / pp, r = e - ch * pp, ky = r / P, kx = r - ky * P;   // ch: 0 .. 2 of f0, 3 .. 5 of f1
        c[(int64_t) i * K + e] = (ch < 3 ? f0 : f1)[(int64_t) (ch % 3) * plane + (int64_t) (py * P + ky) * (gw * P) + px * P + kx];
    }
}

__global__ void k_glv_add(float * __restrict__ a, const float * __restrict__ b, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x; i < n; i += (int64_t) gridDim.x * 256) a[i] += b[i];
}

// a[head][n0], b[head][n1] -> d[head][n0 + n1]: the two cards' keys (or values), n0, n1 float4s a head
__global__ void k_glv_join(const float4 * __restrict__ a, int n0, const float4 * __restrict__ b, int n1, float4 * __restrict__ d, int NH) {
    const int n = n0 + n1;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n * NH; i += gridDim.x * 256) {
        const int h = i / n, r = i - h * n;
        d[i] = r < n0 ? a[h * n0 + r] : b[h * n1 + r - n0];
    }
}

// the pixel shuffle: st[o][c * 4 + s] = the mean of x[src[o][s][j]][c] over j < np (video pooling: 4, else 1)
template <bool R>
__global__ __launch_bounds__(256) void k_glv_shuffle(const float * __restrict__ x, const int * __restrict__ src, float * __restrict__ st, int ns, int np, int D) {
    const int o = blockIdx.x, s = blockIdx.y;
    for (int c = threadIdx.x; c < D; c += 256) {
        float a = 0;
        for (int j = 0; j < np; ++j) a += x[(int64_t) src[((int64_t) o * ns + s) * np + j] * D + c];
        st[((int64_t) o * D + c) * ns + s] = glv_act<R>(a / np);
    }
}

// What two cards share for an image (G9_VISION_DUAL): who has got how far, and how the rows cross. Each card has its own host thread and
// stream. A card's queue never holds a packet that waits for the other card: the host waits (hipEventSynchronize) and launches then. The
// text engine's all-reduce kernels do spin for the other card, and streams share hardware queues, so a queue waiting here for card 1 in
// front of such a kernel, and card 1's push behind the kernel's partner, would stand still for good.
//   exchange g: `ready` once a card's rows can be read (the source, or its copy in host memory), `got` once the other card has them:
//   only then may the source be written again.
struct GlvLink {
    std::mutex m;
    std::condition_variable cv;
    int ready[2] = {}, got[2] = {};             // exchanges whose event below is recorded, by card
    std::vector<hipEvent_t> ev_ready[2], ev_got[2];   // one an exchange: none is recorded twice for an image
    std::exception_ptr err;                     // the first of the two threads' errors; the other one stops at its next wait
    bool p2p = false;
    float * host = nullptr;                     // !p2p: [2][max_patches][D], pinned: K (or the last rows), then V
    void post(int & c) { { std::lock_guard<std::mutex> lk(m); ++c; } cv.notify_all(); }
    void wait(const int & c, int n) {
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [&] { return err || c >= n; });
        if (err) throw std::runtime_error("glimmer vision: the other card stopped");
    }
    void start() { std::lock_guard<std::mutex> lk(m); ready[0] = ready[1] = got[0] = got[1] = 0; err = nullptr; }
    template <class Fn> void guard(Fn && fn) {
        try { fn(); } catch (...) {
            { std::lock_guard<std::mutex> lk(m); if (!err) err = std::current_exception(); }
            cv.notify_all();
        }
    }
};

struct GlvDev {   // this thread's card, for a scope
    int prev = 0;
    explicit GlvDev(int d) { G9_CK(hipGetDevice(&prev)); G9_CK(hipSetDevice(d)); }
    ~GlvDev() { (void) hipSetDevice(prev); }
    GlvDev(const GlvDev &) = delete;
    GlvDev & operator=(const GlvDev &) = delete;
};

// One card's share of the tower. Rank 0, the home card, can do all of it and has the adapter; rank 1 has room for the tokens of half
// of the largest picture, and for the keys and values of all of them.
class GlvRank {
public:
    using Desc = GlimmerVisionGpuDesc;
    struct Part { int t0 = 0, T = 0; std::vector<std::pair<int, int>> segs; };   // this card's tokens [t0, t0 + T) in window order; its windows, from t0

    GlvRank(const Desc & d, int id, int dev, bool resident, bool lazy = false)
        : d_(d), id_(id), dev_(dev), res_(lazy ? false : resident), lazy_(lazy) {
        units(d_, id_, units_);
        for (auto & u : units_) ub_ = std::max(ub_, u.bytes);
        // pack norms/biases and transposed patch weights on host (uploaded eagerly when !lazy_, transiently during run() when lazy_)
        auto put = [&](const float * p, int n) { const size_t o = vec_host_.size(); vec_host_.insert(vec_host_.end(), p, p + n); return o; };
        const int D = d_.D;
        for (auto & L : d_.layers)
            vec_offs_.push_back({put(L.ln1_w, D), put(L.ln1_b, D), put(L.bq, D), put(L.bk, D), put(L.bv, D), put(L.bo, D),
                                 put(L.ln2_w, D), put(L.ln2_b, D), put(L.bup, d_.F), put(L.bdown, D)});
        pre_off_ = put(d_.pre_w, D); preb_off_ = put(d_.pre_b, D); post_off_ = put(d_.post_w, D); postb_off_ = put(d_.post_b, D);
        const int PK = 6 * d_.patch * d_.patch;
        patch_host_.resize((size_t) PK * D);
        for (int o = 0; o < D; ++o) for (int k = 0; k < PK; ++k) patch_host_[(size_t) k * D + o] = d_.patch_w[(size_t) o * PK + k];
        if (lazy_) return;   // 0 bytes idle VRAM: GPU streams, handle, weight slots and scratch allocated transiently on encode()

        GlvDev dv(dev_);
        G9_CK(hipStreamCreateWithFlags(&st_, hipStreamNonBlocking));
        G9_CK(hipStreamCreateWithFlags(&su_, hipStreamNonBlocking));
        GL_RB(rocblas_create_handle(&h_));
        GL_RB(rocblas_set_stream(h_, st_));
        GL_RB(rocblas_set_atomics_mode(h_, rocblas_atomics_not_allowed));   // the same bits every run
        raw_.alloc(ub_);
        for (int i = 0; i < 2; ++i) {
            G9_CK(hipHostMalloc((void **) &stage_[i], ub_));
            G9_CK(hipEventCreateWithFlags(&ev_stage_[i], hipEventDisableTiming));
            G9_CK(hipEventCreateWithFlags(&ev_w_[i], hipEventDisableTiming));
            G9_CK(hipEventCreateWithFlags(&ev_use_[i], hipEventDisableTiming));
        }
        vec_.alloc(vec_host_.size() * 4);
        G9_CK(hipMemcpy(vec_.p, vec_host_.data(), vec_host_.size() * 4, hipMemcpyHostToDevice));
        bind_vecs();
        patch_.alloc(patch_bytes(d_));
        G9_CK(hipMemcpy(patch_.p, patch_host_.data(), patch_host_.size() * 4, hipMemcpyHostToDevice));
        for (auto & b : buf_sizes(d_, id_)) scratch_.emplace_back(b);
        if (res_) {
            for (size_t i = 0; i < units_.size(); ++i) { w_.emplace_back(units_[i].bytes); upload((int) i, w_.back().as<uint16_t>()); }
            G9_CK(hipStreamSynchronize(su_));
        } else for (int i = 0; i < 2; ++i) w_.emplace_back(ub_);
        vec_host_.clear(); vec_host_.shrink_to_fit();
        patch_host_.clear(); patch_host_.shrink_to_fit();
    }
    ~GlvRank() { release_transient(); }
    GlvRank(const GlvRank &) = delete;
    GlvRank & operator=(const GlvRank &) = delete;

    int dev() const { return dev_; }
    bool resident() const { return res_; }
    bool lazy() const { return lazy_; }
    size_t idle_vram_bytes() const {
        if (lazy_) return 0;
        size_t total = raw_.n + vec_.n + patch_.n;
        for (const auto & b : scratch_) total += b.n;
        for (const auto & b : w_) total += b.n;
        return total;
    }
    void sync() {
        if (su_) (void) hipStreamSynchronize(su_);
        if (st_) (void) hipStreamSynchronize(st_);
    }

    // Transiently allocate streaming weight slots (2-slot double buffer) + activation workspace for one image encode (G9_GL_VISION_LAZY=1).
    // Throws std::runtime_error on OOM (never aborts/exits) so GlimmerVisionEncoder cleanly falls back to CPU.
    void acquire_transient(int A, int T_tok, int n_pos, int n_out, int n_pool) {
        if (!lazy_) return;
        GlvDev dv(dev_);
        const std::vector<size_t> bs = buf_sizes_for(d_, id_, (size_t) A, (size_t) T_tok, (size_t) n_pos, (size_t) n_out, (size_t) std::max(1, n_pool));
        size_t need_b = ub_ + 2 * ub_ + vec_host_.size() * 4 + patch_bytes(d_) + ((size_t) 64 << 20);
        for (size_t b : bs) need_b += b;
        const size_t free_b = device_free_bytes();
        if (free_b < need_b) {
            throw std::runtime_error("glimmer vision lazy: " + std::to_string(need_b >> 20) + " MB transient VRAM needed, " +
                                     std::to_string(free_b >> 20) + " MB free on card " + std::to_string(dev_));
        }
        auto try_alloc = [](DevBuf & b, size_t n) {
            b.release();
            if (!n) return;
            const hipError_t e = hipMalloc(&b.p, n);
            if (e != hipSuccess) {
                (void) hipGetLastError();
                throw std::runtime_error("glimmer vision lazy: hipMalloc(" + std::to_string(n >> 20) + " MB) failed: " + hipGetErrorString(e));
            }
            b.n = n;
        };
        try {
            n_up_ = 0;
            G9_CK(hipStreamCreateWithFlags(&st_, hipStreamNonBlocking));
            G9_CK(hipStreamCreateWithFlags(&su_, hipStreamNonBlocking));
            GL_RB(rocblas_create_handle(&h_));
            GL_RB(rocblas_set_stream(h_, st_));
            GL_RB(rocblas_set_atomics_mode(h_, rocblas_atomics_not_allowed));
            try_alloc(raw_, ub_);
            for (int i = 0; i < 2; ++i) {
                const hipError_t he = hipHostMalloc((void **) &stage_[i], ub_);
                if (he != hipSuccess) {
                    (void) hipGetLastError();
                    throw std::runtime_error("glimmer vision lazy: hipHostMalloc(" + std::to_string(ub_ >> 20) + " MB) failed: " + hipGetErrorString(he));
                }
                G9_CK(hipEventCreateWithFlags(&ev_stage_[i], hipEventDisableTiming));
                G9_CK(hipEventCreateWithFlags(&ev_w_[i], hipEventDisableTiming));
                G9_CK(hipEventCreateWithFlags(&ev_use_[i], hipEventDisableTiming));
            }
            try_alloc(vec_, vec_host_.size() * 4);
            G9_CK(hipMemcpyAsync(vec_.p, vec_host_.data(), vec_host_.size() * 4, hipMemcpyHostToDevice, st_));
            bind_vecs();
            try_alloc(patch_, patch_bytes(d_));
            G9_CK(hipMemcpyAsync(patch_.p, patch_host_.data(), patch_host_.size() * 4, hipMemcpyHostToDevice, st_));
            scratch_.resize(bs.size());
            for (size_t i = 0; i < bs.size(); ++i) try_alloc(scratch_[i], bs[i]);
            w_.resize(2);
            for (int i = 0; i < 2; ++i) try_alloc(w_[i], ub_);
        } catch (...) {
            release_transient();
            throw;
        }
    }

    void release_transient() {
        int prev = 0; (void) hipGetDevice(&prev); (void) hipSetDevice(dev_);
        sync();
        for (int i = 0; i < 2; ++i) {
            if (stage_[i]) { (void) hipHostFree(stage_[i]); stage_[i] = nullptr; }
            if (ev_stage_[i]) { (void) hipEventDestroy(ev_stage_[i]); ev_stage_[i] = nullptr; }
            if (ev_w_[i]) { (void) hipEventDestroy(ev_w_[i]); ev_w_[i] = nullptr; }
            if (ev_use_[i]) { (void) hipEventDestroy(ev_use_[i]); ev_use_[i] = nullptr; }
        }
        if (h_) { (void) rocblas_destroy_handle(h_); h_ = nullptr; }
        scratch_.clear(); w_.clear(); raw_.release(); vec_.release(); patch_.release();
        lv_.clear();
        pre_w_ = pre_b_ = post_w_ = post_b_ = nullptr;
        if (su_) { (void) hipStreamDestroy(su_); su_ = nullptr; }
        if (st_) { (void) hipStreamDestroy(st_); st_ = nullptr; }
        (void) hipSetDevice(prev);
    }

    // tokens of a picture that rank 1 takes at most: half of the largest one's
    static int peer_cap(const Desc & d) { return (d.max_patches + 1) / 2; }
    // global layers: one exchange of K and V each
    static int n_global(const Desc & d) { int n = 0; for (int il = 0; il < (int) d.layers.size(); ++il) n += global(d, il); return n; }
    static bool global(const Desc & d, int il) { return il == (int) d.layers.size() - 1 || (il + 1) % d.sparse_factor == 0; }
    // VRAM of either form
    static size_t need(const Desc & d, int id, bool resident) {
        std::vector<Unit> us;
        units(d, id, us);
        size_t ub = 0, all = 0, n = 0;
        for (auto & u : us) { ub = std::max(ub, u.bytes); all += u.bytes; }
        for (size_t b : buf_sizes(d, id)) n += b;
        return n + ub + (resident ? all : 2 * ub) + patch_bytes(d) + ((size_t) 64 << 20);   // rocBLAS's own, the small vectors
    }
    // free VRAM that form is made at: beside its own a little for the others on the card
    static size_t room(const Desc & d, int id, bool resident) { return need(d, id, resident) + std::min(spare(), (size_t) 256 << 20); }
    static size_t spare() { return (size_t) std::max(0, env_int("G9_VISION_SPARE_MB", 1024)) << 20; }
    // the form card dev has the room for; false: none, said in why
    static bool fits(const Desc & d, int id, int dev, bool & resident, bool & lazy, std::string & why) {
        lazy = gl_env_vision_lazy();
        if (lazy) { resident = false; return true; }   // 0 idle VRAM; transient VRAM is checked per encode()
        GlvDev dv(dev);
        const size_t free = device_free_bytes();
        const int want = env_int("G9_VISION_RESIDENT", -1);
        resident = want < 0 ? free >= need(d, id, true) + spare() : want != 0;
        if (free >= room(d, id, resident)) return true;
        why = std::to_string(room(d, id, resident) >> 20) + " MB needed, " + std::to_string(free >> 20) + " MB free on card " + std::to_string(dev);
        return false;
    }

    // the tower for the tokens of p. L: two cards, `other` has the rest of the picture; rank 1 ends with the last norm, and rank 0
    // takes its rows from there
    template <bool R> void run(const GlimmerVisionGpuJob & j, const Part & p, GlvLink * L, const GlvRank * other) {
        const int T = p.T, D = d_.D, FF = d_.F, NH = d_.NH, hd = D / NH, NL = (int) d_.layers.size();
        GlvDev dv(dev_);
        auto up = [&](int b, const void * s, size_t n) { G9_CK(hipMemcpyWithStream(scratch_[b].p, s, n, hipMemcpyHostToDevice, st_)); };
        const int P = d_.patch, PK = 6 * P * P;
        const size_t plane = (size_t) j.T * P * P, frame = 3 * plane;   // floats
        for (double & x : prof_) x = 0;
        mark(-1);
        up(U, j.f0, frame * 4);   // all the pixels: a window's patches are rows from all over them
        const bool still = !j.f1 || j.f1 == j.f0;
        if (!still) G9_CK(hipMemcpyWithStream(F(U) + frame, j.f1, frame * 4, hipMemcpyHostToDevice, st_));
        up(PERM, j.perm + p.t0, (size_t) T * 4);
        up(H, j.pos + (size_t) p.t0 * D, (size_t) T * D * 4);
        up(CS, j.cs, (size_t) j.n_pos * (hd / 4) * 8);
        up(PW, j.pos_w + p.t0, (size_t) T * 4);
        up(PH, j.pos_h + p.t0, (size_t) T * 4);
        if (id_ == 0) up(SRC, j.src, (size_t) j.n_out * 4 * j.n_pool * 4);
        mark(P_UP);
        auto tap = [&](const std::string & name, const float * b, const float * bias, bool raster = false) {   // the CPU encoder's debug taps (one card)
            if (!j.debug) return;
            std::vector<float> o((size_t) T * D), bi(D, 0.0f);
            G9_CK(hipMemcpyWithStream(o.data(), b, o.size() * 4, hipMemcpyDeviceToHost, st_));
            if (bias) G9_CK(hipMemcpyWithStream(bi.data(), bias, (size_t) D * 4, hipMemcpyDeviceToHost, st_));
            for (size_t i = 0; i < o.size(); ++i) o[i] += bi[i % D];
            if (raster) {   // out of the window order
                std::vector<float> r(o.size());
                for (int i = 0; i < T; ++i) memcpy(&r[(size_t) j.perm[i] * D], &o[(size_t) i * D], (size_t) D * 4);
                o.swap(r);
            }
            (*j.debug)(name.c_str(), o.data(), T, D);
        };
        float * x = F(X), * y = F(Y), * h = F(H), * u = F(U);
        const auto ln = [&](const float * add, const float * bias, const float * w, const float * b, float * out) {
            k_glv_res_ln<R><<<T, 256, 0, st_>>>(x, add, bias, w, b, d_.eps, out, D);
            mark(P_LN);
        };
        const auto gelu = [&](const float * b, int n, int N) { k_glv_gelu<R><<<dim3((N + 255) / 256, n), 256, 0, st_>>>(u, b, n, N); mark(P_GELU); };
        // the patch embedding, x[t][D] = patch[t][PK] . w[PK][D], and the position table: in window order from the start
        const float one = 1, zero = 0;
        k_glv_patches<<<T, 256, 0, st_>>>(F(U), still ? F(U) : F(U) + frame, scratch_[PERM].as<int>(), F(QKV), P, j.gw, (int64_t) plane);
        GL_RB(rocblas_sgemm(h_, rocblas_operation_none, rocblas_operation_none, D, T, PK, &one, patch_.as<float>(), D, F(QKV), PK, &zero, x, D));
        tap("patch_embd", x, nullptr, true);
        k_glv_add<<<4096, 256, 0, st_>>>(x, h, (int64_t) T * D);
        tap("after_posemb", x, nullptr, true);
        mark(P_PATCH);
        ln(nullptr, nullptr, pre_w_, pre_b_, nullptr);
        const float * hb = nullptr;   // the ffn_down bias of the layer before
        int nx = 0;                   // exchanges so far
        for (int il = 0; il < NL; ++il) {
            const auto & v = lv_[il];
            const uint16_t * w = begin_unit(il);
            const Unit & un = units_[il];
            auto M = [&](int g) { return w + un.off[g] / 2; };
            mark(P_WAIT);
            ln(il ? h : nullptr, hb, v[0], v[1], y);
            if (il) tap("layer_out-" + std::to_string(il - 1), x, nullptr); else tap("layer_inp_normed-0", y, nullptr);
            mm(M(0), 3 * D, D, y, T, F(QKV));
            if (L && il && global(d_, il - 1)) taken(*L, nx);   // K and V are written again: the other card has the last ones
            k_glv_qkv<<<T, 256, 0, st_>>>(F(QKV), v[2], v[3], v[4], scratch_[PW].as<int>(), scratch_[PH].as<int>(), scratch_[CS].as<float2>(), F(Q), F(K), F(V),
                                          1.0f / sqrtf((float) hd), T, D, hd);
            mark(P_QKV);
            if (!global(d_, il)) for (auto & sg : p.segs) attn({sg.first, sg.second, sg.first, sg.second}, F(K), F(V), T, T, y);
            else if (!L) attn({0, T, 0, T}, F(K), F(V), T, T, y);
            else {   // this card's queries, every token's keys and values
                swap_kv(*L, *other, nx++, p, j.T);
                attn({0, T, 0, j.T}, F(QKV), F(QKV) + (size_t) j.T * D, T, j.T, y);
            }
            if (R) k_glv_act<<<4096, 256, 0, st_>>>(y, (int64_t) T * D);
            mm(M(1), D, D, y, T, h);
            if (il == 0) tap("attn_out-0", h, v[5]);
            ln(h, v[5], v[6], v[7], y);
            mm(M(2), FF, D, y, T, u);
            gelu(v[8], T, FF);
            mm(M(3), D, FF, u, T, h);
            hb = v[9];
            if (il == 0) tap("ffn_out-0", h, hb);
            end_unit(il);
        }
        ln(h, hb, post_w_, post_b_, nullptr);
        if (L) {   // rank 1's rows behind rank 0's
            const size_t at = (size_t) (id_ ? p.t0 : T) * D, nb = (size_t) (id_ ? T : j.T - T) * D * 4;
            if (id_) {
                taken(*L, nx);
                if (!L->p2p) G9_CK(hipMemcpyAsync(L->host + at, x, nb, hipMemcpyDeviceToHost, st_));
                G9_CK(hipEventRecord(L->ev_ready[1][nx], st_));
                L->post(L->ready[1]);
                mark(P_ROWS);
                return;
            }
            arrived(*L, nx);
            fetch(*L, *other, x + at, other->F(X), at, nb);
            mark(P_ROWS);
        }
        const int n = j.n_out, N1 = d_.mm0.N, N2 = d_.mm1.N, N3 = d_.mm2.N;
        k_glv_shuffle<R><<<dim3(n, 4), 256, 0, st_>>>(x, scratch_[SRC].as<int>(), y, 4, j.n_pool, D);
        const uint16_t * w = begin_unit(NL);
        mm(w + units_[NL].off[0] / 2, N1, 4 * D, y, n, u);
        gelu(nullptr, n, N1);
        mm(w + units_[NL].off[1] / 2, N2, N1, u, n, y);
        std::swap(u, y);
        gelu(nullptr, n, N2);
        end_unit(NL);
        w = begin_unit(NL + 1);
        mm(w, N3, N2, u, n, h);
        end_unit(NL + 1);
        G9_CK(hipMemcpyWithStream(j.out, h, (size_t) n * N3 * 4, hipMemcpyDeviceToHost, st_));
        mark(P_DOWN);
    }

    // G9_VISION_PROF=1: ms by part, a wait behind each (stderr)
    static bool prof_on() { static const bool on = env_int("G9_VISION_PROF", 0) != 0; return on; }
    void prof_print(bool dual) const {
        static const char * nm[NP] = {"copies in", "patch embedding", "norms", "matmuls", "qkv", "scores", "softmax", "p.v", "gelu", "weights", "copy out",
                                      "waiting for the other card", "p2p kv", "p2p rows"};
        const std::string who = dual ? "GPU " + std::to_string(dev_) : "GPU";
        for (int i = 0; i < NP; ++i) if (prof_[i] > 0) fprintf(stderr, "glimmer vision: %s: %s %.1f ms\n", who.c_str(), nm[i], prof_[i]);
    }

private:
    struct Unit { std::vector<std::vector<Desc::M>> g; std::vector<size_t> off; size_t bytes = 0; };   // GEMMs' weights; one of several matrices: concatenated N
    static void units(const Desc & d, int id, std::vector<Unit> & u) {
        auto add = [&](std::vector<std::vector<Desc::M>> g) {
            Unit x;
            for (auto & v : g) { x.off.push_back(x.bytes); for (auto & m : v) x.bytes += (size_t) m.K * m.N * 2; }
            x.g = std::move(g);
            u.push_back(std::move(x));
        };
        for (auto & L : d.layers) add({{L.q, L.k, L.v}, {L.o}, {L.up}, {L.down}});
        if (id) return;   // the adapter: the home card's
        add({{d.mm0}, {d.mm1}});
        add({{d.mm2}});
    }
    enum { X, Y, QKV, Q, K, V, S, H, U, W, CS, PW, PH, SRC, PERM, NBUF };
    static constexpr int HG = 2;   // heads a softmax launch
    static size_t patch_bytes(const Desc & d) { return (size_t) 6 * d.patch * d.patch * d.D * 4; }
    // Two cards need no more on the home card than one: K and V hold this card's rows and behind them the other's, both together at most
    // T; QKV, free once they are made from it, holds all tokens' keys and values in one piece.
    static std::vector<size_t> buf_sizes_for(const Desc & d, int id, size_t A, size_t T, size_t n_pos, size_t n_out, size_t n_pool) {
        const size_t D = d.D;
        const size_t PK = (size_t) 6 * d.patch * d.patch;   // floats a patch (two frames): the picture's pixels go through U, its im2col rows through QKV
        std::vector<size_t> b(NBUF);
        b[X] = (id ? T : A) * D * 4;
        b[Q] = b[Y] = b[H] = T * D * 4; b[K] = b[V] = A * D * 4;
        b[QKV] = std::max(T * std::max(3 * D, PK), 2 * A * D) * 4;
        b[S] = T * (A + 16) * HG * 4;   // score_ld(nk) * nq of any nq <= T queries, nk <= A keys
        b[U] = std::max(T * d.F, A * PK) * 4;
        for (size_t x : {3 * D * D, D * d.F}) b[W] = std::max(b[W], x * 4);   // one matmul's weights
        b[CS] = std::max<size_t>(A + 2, n_pos) * (D / d.NH / 4) * 8; b[PW] = b[PH] = b[PERM] = T * 4;
        if (id == 0) {   // the adapter
            const size_t din = D * 4, N1 = d.mm0.N, N2 = d.mm1.N, N3 = d.mm2.N;
            b[Y] = std::max(b[Y], n_out * std::max(din, N2) * 4); b[H] = std::max(b[H], n_out * N3 * 4); b[U] = std::max(b[U], n_out * std::max(N1, N2) * 4);
            for (size_t x : {din * N1, N1 * N2, N2 * N3}) b[W] = std::max(b[W], x * 4);
            b[SRC] = std::max<size_t>(T, n_out * 4 * std::max<size_t>(1, n_pool)) * 4;
        }
        return b;
    }
    static std::vector<size_t> buf_sizes(const Desc & d, int id) {
        const size_t A = d.max_patches;
        const size_t T = id ? peer_cap(d) : d.max_patches;
        return buf_sizes_for(d, id, A, T, A + 2, T / 4, 1);
    }
    void bind_vecs() {
        lv_.clear();
        for (auto & o : vec_offs_) { lv_.emplace_back(); for (int i = 0; i < 10; ++i) lv_.back()[i] = vec_.as<float>() + o[i]; }
        pre_w_ = vec_.as<float>() + pre_off_; pre_b_ = vec_.as<float>() + preb_off_;
        post_w_ = vec_.as<float>() + post_off_; post_b_ = vec_.as<float>() + postb_off_;
    }
    float * F(int i) const { return scratch_[i].as<float>(); }

    void upload(int u, uint16_t * dst) {   // file -> pinned -> card -> bf16 [K][N], on su_
        const int s = n_up_++ & 1;
        G9_CK(hipEventSynchronize(ev_stage_[s]));
        const Unit & U_ = units_[u];
        size_t o = 0;
        std::vector<std::pair<const char *, size_t>> parts;
        for (auto & v : U_.g) for (auto & m : v) { parts.push_back({(const char *) m.data, o}); o += (size_t) m.K * m.N * 2; }
        parts.push_back({nullptr, o});
        // the page cache -> the pinned buffer: a few threads, one alone gives half of the bus
        constexpr size_t PC = (size_t) 4 << 20;
        std::atomic<size_t> next{0};
        std::vector<std::pair<const char *, std::pair<size_t, size_t>>> pc;
        for (size_t i = 0; i + 1 < parts.size(); ++i)
            for (size_t a = parts[i].second; a < parts[i + 1].second; a += PC) pc.push_back({parts[i].first + (a - parts[i].second), {a, std::min(PC, parts[i + 1].second - a)}});
        auto work = [&] { for (size_t i; (i = next.fetch_add(1)) < pc.size();) memcpy(stage_[s] + pc[i].second.first, pc[i].first, pc[i].second.second); };
        std::vector<std::thread> th;
        for (int i = 0; i < 3; ++i) th.emplace_back(work);
        work();
        for (auto & x : th) x.join();
        G9_CK(hipMemcpyAsync(raw_.p, stage_[s], o, hipMemcpyHostToDevice, su_));
        G9_CK(hipEventRecord(ev_stage_[s], su_));
        o = 0;
        for (size_t g = 0; g < U_.g.size(); ++g) {
            int nt = 0, n0 = 0;
            for (auto & m : U_.g[g]) nt += m.N;
            for (auto & m : U_.g[g]) {
                k_glv_w<<<dim3((m.N + 15) / 16, (m.K + 15) / 16), 256, 0, su_>>>((const uint16_t *) (raw_.as<char>() + o), dst + U_.off[g] / 2, m.N, m.K, n0, nt);
                n0 += m.N; o += (size_t) m.K * m.N * 2;
            }
        }
    }
    const uint16_t * begin_unit(int u) {
        if (res_) return w_[u].as<uint16_t>();
        const int s = u & 1;
        G9_CK(hipStreamWaitEvent(su_, ev_use_[s], 0));   // unit u - 2 is done with the slot
        upload(u, w_[s].as<uint16_t>());
        G9_CK(hipEventRecord(ev_w_[s], su_));
        G9_CK(hipStreamWaitEvent(st_, ev_w_[s], 0));
        return w_[s].as<uint16_t>();
    }
    void end_unit(int u) { if (!res_) G9_CK(hipEventRecord(ev_use_[u & 1], st_)); }

    enum { P_UP, P_PATCH, P_LN, P_MM, P_QKV, P_SCORE, P_SOFT, P_PV, P_GELU, P_WAIT, P_DOWN, P_PEER, P_P2P, P_ROWS, NP };
    void mark(int c) {   // c < 0: from here on
        if (!prof_on()) return;
        G9_CK(hipStreamSynchronize(st_));
        const auto t = std::chrono::steady_clock::now();
        if (c >= 0) prof_[c] += std::chrono::duration<double, std::milli>(t - tp_).count();
        tp_ = t;
    }
    double prof_[NP] = {};
    std::chrono::steady_clock::time_point tp_;

    // out[t][N] = x[t][K] . w[K][N]
    void mm(const uint16_t * w, int N, int K_, const float * x, int T, float * out) {
        const float one = 1, zero = 0;
        k_glv_b2f<<<4096, 256, 0, st_>>>(w, F(W), (int64_t) N * K_);
        GL_RB(rocblas_sgemm(h_, rocblas_operation_none, rocblas_operation_none, N, T, K_, &one, F(W), N, x, K_, &zero, out, N));
        mark(P_MM);
    }

    // y[t][D] = heads of the queries [q0, q0 + nq), softmax(q k^T) v over the keys [k0, k0 + nk); Tq, Tk: tokens a head in Q and in k, v
    struct Seg { int q0, nq, k0, nk; };
    void attn(const Seg & a, const float * k, const float * v, int Tq, int Tk, float * y) {
        const int NH = d_.NH, D = d_.D, hd = D / NH;
        const float one = 1, zero = 0;
        const int ld = score_ld(a.nk);
        const int64_t nn = (int64_t) a.nq * ld;   // a head's scores
        for (int g0 = 0; g0 < NH; g0 += HG) {
            const int ng = std::min(HG, NH - g0);
            auto at = [&](const float * b, int g, int T, int o) { return b + ((int64_t) (g0 + g) * T + o) * hd; };
            for (int g = 0; g < ng; ++g)   // s[query][key]
                GL_RB(rocblas_sgemm(h_, rocblas_operation_transpose, rocblas_operation_none, a.nk, a.nq, hd, &one, at(k, g, Tk, a.k0), hd,
                                    at(F(Q), g, Tq, a.q0), hd, &zero, F(S) + g * nn, ld));
            mark(P_SCORE);
            k_glv_softmax<<<dim3(a.nq, ng), 256, 0, st_>>>(F(S), a.nq, a.nk, ld);
            mark(P_SOFT);
            for (int g = 0; g < ng; ++g)
                GL_RB(rocblas_sgemm(h_, rocblas_operation_none, rocblas_operation_none, hd, a.nq, a.nk, &one, at(v, g, Tk, a.k0), hd, F(S) + g * nn, ld, &zero,
                                    y + (int64_t) a.q0 * D + (g0 + g) * hd, D));
            mark(P_PV);
        }
    }

    // ---- two cards (GlvLink)
    void arrived(GlvLink & L, int g) {   // the other card's rows of exchange g can be read
        L.wait(L.ready[id_ ^ 1], g + 1);
        G9_CK(hipEventSynchronize(L.ev_ready[id_ ^ 1][g]));
        mark(P_PEER);
    }
    void taken(GlvLink & L, int n) {     // the other card has this one's rows of the first n exchanges
        if (n < 1) return;
        L.wait(L.got[id_ ^ 1], n);
        G9_CK(hipEventSynchronize(L.ev_got[id_ ^ 1][n - 1]));
        mark(P_PEER);
    }
    // on the reader's stream, so that its next kernel sees them: nothing tells a card that another one wrote its memory
    void fetch(const GlvLink & L, const GlvRank & o, float * dst, const float * src, size_t host_at, size_t bytes) {
        if (L.p2p) G9_CK(hipMemcpyPeerAsync(dst, dev_, src, o.dev_, bytes, st_));
        else G9_CK(hipMemcpyAsync(dst, L.host + host_at, bytes, hipMemcpyHostToDevice, st_));
    }
    // exchange g: both cards' K and V, [head][card's tokens][hd] each -> QKV: K then V, [head][A][hd]
    void swap_kv(GlvLink & L, const GlvRank & o, int g, const Part & p, int A) {
        const size_t D = d_.D, mine = (size_t) p.T * D, his = (size_t) (A - p.T) * D, all = (size_t) A * D;   // floats
        const size_t at = (size_t) p.t0 * D, his_at = id_ ? 0 : mine;
        const int buf[2] = {K, V};
        if (!L.p2p) for (int i = 0; i < 2; ++i) G9_CK(hipMemcpyAsync(L.host + i * all + at, F(buf[i]), mine * 4, hipMemcpyDeviceToHost, st_));
        G9_CK(hipEventRecord(L.ev_ready[id_][g], st_));
        L.post(L.ready[id_]);
        arrived(L, g);
        for (int i = 0; i < 2; ++i) fetch(L, o, F(buf[i]) + mine, o.F(buf[i]), i * all + his_at, his * 4);
        G9_CK(hipEventRecord(L.ev_got[id_][g], st_));
        L.post(L.got[id_]);
        mark(P_P2P);
        const int NH = d_.NH, n_mine = (int) (mine / NH / 4), n_his = (int) (his / NH / 4);
        for (int i = 0; i < 2; ++i) {
            const float4 * a = (const float4 *) F(buf[i]), * b = (const float4 *) (F(buf[i]) + mine);
            float4 * d = (float4 *) (F(QKV) + i * all);
            if (id_ == 0) k_glv_join<<<4096, 256, 0, st_>>>(a, n_mine, b, n_his, d, NH);
            else k_glv_join<<<4096, 256, 0, st_>>>(b, n_his, a, n_mine, d, NH);
        }
        mark(P_QKV);
    }

    const Desc & d_;
    const int id_, dev_;
    const bool res_, lazy_;
    size_t ub_ = 0;
    hipStream_t st_ = nullptr, su_ = nullptr;
    rocblas_handle h_ = nullptr;
    std::vector<Unit> units_;
    std::vector<DevBuf> w_, scratch_;
    DevBuf raw_, vec_, patch_;
    std::vector<float> vec_host_, patch_host_;
    std::vector<std::array<size_t, 10>> vec_offs_;
    size_t pre_off_ = 0, preb_off_ = 0, post_off_ = 0, postb_off_ = 0;
    char * stage_[2] = {};
    hipEvent_t ev_stage_[2] = {}, ev_w_[2] = {}, ev_use_[2] = {};
    int n_up_ = 0;
    std::vector<std::array<const float *, 10>> lv_;   // ln1 w b, bq bk bv bo, ln2 w b, bup bdown
    const float * pre_w_ = nullptr, * pre_b_ = nullptr, * post_w_ = nullptr, * post_b_ = nullptr;
};

class GlvGpu final : public GlimmerVisionGpu {
public:
    using Desc = GlimmerVisionGpuDesc;
    // dev1 < 0: one card; note: why, when a second one was asked for
    GlvGpu(const Desc & d, int dev0, bool res0, bool lazy0, int dev1, bool res1, bool lazy1, const std::string & note)
        : d_(d), note_(note), lazy_(lazy0) {
        if (dev1 < 0) { r_[0] = std::make_unique<GlvRank>(d_, 0, dev0, res0, lazy0); return; }
        // each card's weights from a thread of its own
        both([&] { r_[0] = std::make_unique<GlvRank>(d_, 0, dev0, res0, lazy0); },
             [&] { r_[1] = std::make_unique<GlvRank>(d_, 1, dev1, res1, lazy1); });
        const int dev[2] = {dev0, dev1}, n = GlvRank::n_global(d_) + 1;   // the last one: the finished rows
        for (int r = 0; r < 2; ++r) {
            GlvDev dv(dev[r]);
            for (auto * v : {&link_.ev_ready[r], &link_.ev_got[r]}) {
                v->resize(n);
                for (auto & e : *v) G9_CK(hipEventCreateWithFlags(&e, hipEventDisableTiming | hipEventReleaseToSystem));   // another card reads what it stands behind
            }
        }
        link_.p2p = reach(dev0, dev1);
        if (!link_.p2p) G9_CK(hipHostMalloc((void **) &link_.host, (size_t) 2 * d_.max_patches * d_.D * 4, hipHostMallocPortable));
    }
    ~GlvGpu() override {
        for (auto & r : r_) if (r) { GlvDev dv(r->dev()); r->sync(); }   // neither reads the other's memory any more
        for (int r = 0; r < 2; ++r) for (auto * v : {&link_.ev_ready[r], &link_.ev_got[r]}) for (auto & e : *v) (void) hipEventDestroy(e);
        if (link_.host) (void) hipHostFree(link_.host);
    }
    int max_patches() const override { return d_.max_patches; }
    size_t vram_bytes() const { return r_[0]->idle_vram_bytes() + (r_[1] ? r_[1]->idle_vram_bytes() : 0); }
    std::string info() const override {
        const auto w = [&](int r) { return std::string(r_[r]->lazy() ? "lazy (0 MiB idle)" : r_[r]->resident() ? "resident" : "streamed"); };
        if (!r_[1]) return "card " + std::to_string(r_[0]->dev()) + ", weights " + w(0) + (note_.empty() ? "" : " (one card: " + note_ + ")");
        return "cards " + std::to_string(r_[0]->dev()) + "+" + std::to_string(r_[1]->dev()) + ", weights " + w(0) + "+" + w(1) +
               (link_.p2p ? ", P2P" : ", exchanges through host memory");
    }
    void run(const GlimmerVisionGpuJob & j) override { if (d_.bf16_act) go<true>(j); else go<false>(j); }

private:
    // a here, b on a thread; both are done when it returns or throws
    template <class A, class B> static void both(A && a, B && b) {
        std::exception_ptr ea, eb;
        std::thread t([&] { try { b(); } catch (...) { eb = std::current_exception(); } });
        try { a(); } catch (...) { ea = std::current_exception(); }
        t.join();
        if (ea) std::rethrow_exception(ea);
        if (eb) std::rethrow_exception(eb);
    }
    // each card reaches the other's memory. If not, or with G9_RS_P2P=0 (as the text engine's exchanges): host memory, and no peer
    // copy at all, as those fault on a machine where only one card has a large BAR
    static bool reach(int a, int b) {
        if (env_int("G9_RS_P2P", 2) <= 0) return false;
        const int dev[2] = {a, b};
        for (int r = 0; r < 2; ++r) {
            int can = 0;
            if (hipDeviceCanAccessPeer(&can, dev[r], dev[r ^ 1]) != hipSuccess || !can) { (void) hipGetLastError(); return false; }
        }
        for (int r = 0; r < 2; ++r) {
            GlvDev dv(dev[r]);
            const hipError_t e = hipDeviceEnablePeerAccess(dev[r ^ 1], 0);
            (void) hipGetLastError();
            if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled) return false;
        }
        return true;
    }

    template <bool R> void go(const GlimmerVisionGpuJob & j) {
        std::lock_guard<std::mutex> lk(mu_);
        const int T = j.T;
        if (T < 1 || T > d_.max_patches || j.n_pos > d_.max_patches + 2) throw std::runtime_error("glimmer vision: an image past the card's buffers");
        if (j.gw < 1 || T % j.gw) throw std::runtime_error("glimmer vision: not a whole grid of patches");
        const auto t0 = std::chrono::steady_clock::now();
        // small pictures, and the debug taps (which want whole layers), on the home card alone
        int s = r_[1] && !j.debug ? glimmer_vision_split(j.segs, GlvRank::peer_cap(d_)) : 0;
        // G9_GL_VISION_LAZY=1: allocate transient 2-slot streaming buffers + workspace for this encode only, then release all VRAM before returning
        struct LazyGuard {
            GlvRank * r0 = nullptr, * r1 = nullptr;
            ~LazyGuard() {
                if (r0) { GlvDev dv(r0->dev()); r0->sync(); }
                if (r1) { GlvDev dv(r1->dev()); r1->sync(); }
                if (r0) r0->release_transient();
                if (r1) r1->release_transient();
            }
        } lazy_guard;
        GlvRank::Part p[2];
        if (s) {
            p[1].t0 = j.segs[s].first;
            p[0].T = p[1].t0;
            p[1].T = T - p[1].t0;
            for (int i = 0; i < (int) j.segs.size(); ++i) p[i >= s].segs.push_back({j.segs[i].first - p[i >= s].t0, j.segs[i].second});
        }
        if (lazy_) {
            if (s) {
                try {
                    r_[1]->acquire_transient(T, p[1].T, j.n_pos, 0, 1);
                    lazy_guard.r1 = r_[1].get();
                } catch (const std::exception &) {
                    s = 0;   // card 1 tight: fall back to home card alone
                }
            }
            r_[0]->acquire_transient(T, s ? p[0].T : T, j.n_pos, j.n_out, j.n_pool);
            lazy_guard.r0 = r_[0].get();
        }
        if (!s) r_[0]->run<R>(j, {0, T, j.segs}, nullptr, nullptr);
        else {
            link_.start();
            both([&] { link_.guard([&] { r_[0]->run<R>(j, p[0], &link_, r_[1].get()); }); },
                 [&] { link_.guard([&] { r_[1]->run<R>(j, p[1], &link_, r_[0].get()); }); });
            if (link_.err) {   // nothing of this image may still run when the next one starts
                for (auto & r : r_) { GlvDev dv(r->dev()); r->sync(); }
                std::rethrow_exception(link_.err);
            }
        }
        if (GlvRank::prof_on()) {
            r_[0]->prof_print(s != 0);
            if (s) {
                r_[1]->prof_print(true);
                fprintf(stderr, "glimmer vision: GPUs %d+%d: %d+%d patches\n", r_[0]->dev(), r_[1]->dev(), j.segs[s].first, T - j.segs[s].first);
            }
            fprintf(stderr, "glimmer vision: GPU: total %.1f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        const size_t no = (size_t) j.n_out * d_.mm2.N;
        for (size_t i = 0; i < no; ++i) if (!std::isfinite(j.out[i])) throw std::runtime_error("glimmer vision: not a finite number");
    }

    const Desc d_;
    const std::string note_;
    const bool lazy_ = false;
    std::mutex mu_;
    GlvLink link_;
    std::unique_ptr<GlvRank> r_[2];   // [1]: null with one card
};

} // namespace

std::unique_ptr<GlimmerVisionGpu> glimmer_vision_gpu_make(const GlimmerVisionGpuDesc & d, int dev, int dev1, std::string & why) {
    int n_dev = 0;
    if (hipGetDeviceCount(&n_dev) != hipSuccess || dev < 0 || dev >= n_dev) { why = "no card " + std::to_string(dev); return nullptr; }
    auto bad = [](const GlimmerVisionGpuDesc::M & m) { return !m.bf16 || !m.data; };
    for (auto & L : d.layers) if (bad(L.q) || bad(L.k) || bad(L.v) || bad(L.o) || bad(L.up) || bad(L.down)) { why = "a weight matrix is not bf16"; return nullptr; }
    if (bad(d.mm0) || bad(d.mm1) || bad(d.mm2)) { why = "a projector matrix is not bf16"; return nullptr; }
    if (d.D % 256 || d.D > 8192 || d.D / d.NH % 4 || d.n_merge != 2 || d.patch < 1 || !d.patch_w) { why = "an unknown shape"; return nullptr; }
    bool res0 = false, res1 = false, lazy0 = false, lazy1 = false;
    if (!GlvRank::fits(d, 0, dev, res0, lazy0, why)) return nullptr;
    std::string note;   // why the second card stays out
    if (dev1 == dev) dev1 = -1;
    if (dev1 >= n_dev) { note = "no card " + std::to_string(dev1); dev1 = -1; }
    if (dev1 >= 0 && !GlvRank::fits(d, 1, dev1, res1, lazy1, note)) dev1 = -1;
    if (lazy0) fprintf(stderr, "glimmer: G9_GL_VISION_LAZY=1 (0 MiB idle VRAM on card %d; streaming buffers allocated transiently on encode)\n", dev);
    return std::make_unique<GlvGpu>(d, dev, res0, lazy0, dev1, res1, lazy1, note);
}

size_t glimmer_vision_gpu_need_bytes(const std::string & mmproj_path, int max_tokens) {
    GGUFFile f;
    f.open(mmproj_path);
    const std::string type = f.get_str("clip.vision.projector_type", f.get_str("clip.projector_type"));
    if (type != "muse-glimmer-1.5" && type != "muse-glimmer")
        throw std::runtime_error(mmproj_path + ": projector type \"" + type + "\", not muse-glimmer-1.5");
    GlimmerVisionHParams hp;   // as GlimmerVisionEncoder::Impl::load
    hp.n_merge = (int) f.get_int("clip.vision.spatial_merge_size", 2);
    if (type != "muse-glimmer-1.5") { hp.video_pool = 1; hp.video_max_frame_tokens = 144; }
    GlimmerVisionGpuDesc d;    // shapes only
    auto m = [&](const std::string & n) { const TensorInfo & t = f.at(n); GlimmerVisionGpuDesc::M x; x.K = (int) t.ne[0]; x.N = (int) t.ne[1]; return x; };
    d.D = (int) f.get_int("clip.vision.embedding_length");
    d.F = (int) f.get_int("clip.vision.feed_forward_length");
    d.NH = (int) f.get_int("clip.vision.attention.head_count");
    d.patch = (int) f.get_int("clip.vision.patch_size");
    d.n_merge = hp.n_merge;
    d.max_patches = glimmer_vision_max_patches(hp, std::max(1, std::min(max_tokens, 4096)));
    if (d.D < 4 || d.F < 1 || d.NH < 1 || d.D / d.NH < 4 || d.patch < 1) throw std::runtime_error(mmproj_path + ": a vision tower of an unknown shape");
    for (int64_t il = 0, n = f.get_int("clip.vision.block_count"); il < n; ++il) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        GlimmerVisionGpuDesc::L l{};
        l.q = m(p + "attn_q.weight"); l.k = m(p + "attn_k.weight"); l.v = m(p + "attn_v.weight"); l.o = m(p + "attn_out.weight");
        l.up = m(p + "ffn_up.weight"); l.down = m(p + "ffn_down.weight");
        d.layers.push_back(l);
    }
    d.mm0 = m("mm.0.weight"); d.mm1 = m("mm.1.weight"); d.mm2 = m("mm.2.weight");
    const size_t eager = GlvRank::room(d, 0, env_int("G9_VISION_RESIDENT", 0) != 0);   // the same with a second card, which itself takes less
    return gl_vision_idle_vram_bytes(gl_env_vision_lazy(), eager);
}
