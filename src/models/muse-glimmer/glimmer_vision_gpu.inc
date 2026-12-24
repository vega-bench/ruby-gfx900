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

// s[head][query][key], rows ld apart -> its softmax over the S keys, in place; a block a query
__global__ __launch_bounds__(256) void k_glv_softmax(float * __restrict__ s, int S, int ld) {   // grid (S, heads)
    __shared__ float red[8];
    const int tid = threadIdx.x, lane = tid & 63, wv = tid >> 6;
    float * r = s + ((int64_t) blockIdx.y * S + blockIdx.x) * ld;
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

class GlvGpu final : public GlimmerVisionGpu {
public:
    using Desc = GlimmerVisionGpuDesc;
    GlvGpu(const Desc & d, int dev, bool resident) : d_(d), dev_(dev), res_(resident) {
        G9_CK(hipStreamCreateWithFlags(&st_, hipStreamNonBlocking));
        G9_CK(hipStreamCreateWithFlags(&su_, hipStreamNonBlocking));
        GL_RB(rocblas_create_handle(&h_));
        GL_RB(rocblas_set_stream(h_, st_));
        GL_RB(rocblas_set_atomics_mode(h_, rocblas_atomics_not_allowed));   // the same bits every run
        units(d_, units_);
        size_t ub = 0;
        for (auto & u : units_) ub = std::max(ub, u.bytes);
        raw_.alloc(ub);
        for (int i = 0; i < 2; ++i) {
            G9_CK(hipHostMalloc((void **) &stage_[i], ub));
            G9_CK(hipEventCreateWithFlags(&ev_stage_[i], hipEventDisableTiming));
            G9_CK(hipEventCreateWithFlags(&ev_w_[i], hipEventDisableTiming));
            G9_CK(hipEventCreateWithFlags(&ev_use_[i], hipEventDisableTiming));
        }
        // norms and biases: always on the card
        std::vector<float> v;
        auto put = [&](const float * p, int n) { const size_t o = v.size(); v.insert(v.end(), p, p + n); return o; };
        const int D = d_.D;
        std::vector<std::array<size_t, 10>> of;
        for (auto & L : d_.layers)
            of.push_back({put(L.ln1_w, D), put(L.ln1_b, D), put(L.bq, D), put(L.bk, D), put(L.bv, D), put(L.bo, D), put(L.ln2_w, D), put(L.ln2_b, D),
                          put(L.bup, d_.F), put(L.bdown, D)});
        const size_t pre = put(d_.pre_w, D), preb = put(d_.pre_b, D), post = put(d_.post_w, D), postb = put(d_.post_b, D);
        vec_.alloc(v.size() * 4);
        G9_CK(hipMemcpy(vec_.p, v.data(), v.size() * 4, hipMemcpyHostToDevice));
        for (auto & o : of) { lv_.emplace_back(); for (int i = 0; i < 10; ++i) lv_.back()[i] = vec_.as<float>() + o[i]; }
        pre_w_ = vec_.as<float>() + pre; pre_b_ = vec_.as<float>() + preb; post_w_ = vec_.as<float>() + post; post_b_ = vec_.as<float>() + postb;
        // the patch embedding, fp32 [K][D]: always on the card (7 MB)
        const int PK = 6 * d_.patch * d_.patch;
        std::vector<float> pw((size_t) PK * D);
        for (int o = 0; o < D; ++o) for (int k = 0; k < PK; ++k) pw[(size_t) k * D + o] = d_.patch_w[(size_t) o * PK + k];
        patch_.alloc(patch_bytes(d_));
        G9_CK(hipMemcpy(patch_.p, pw.data(), pw.size() * 4, hipMemcpyHostToDevice));
        for (auto & b : buf_sizes(d_)) scratch_.emplace_back(b);
        if (res_) {
            for (size_t i = 0; i < units_.size(); ++i) { w_.emplace_back(units_[i].bytes); upload((int) i, w_.back().as<uint16_t>()); }
            G9_CK(hipStreamSynchronize(su_));
        } else for (int i = 0; i < 2; ++i) w_.emplace_back(ub);
    }
    ~GlvGpu() override {
        int prev = 0; (void) hipGetDevice(&prev); (void) hipSetDevice(dev_);
        (void) hipStreamSynchronize(su_); (void) hipStreamSynchronize(st_);
        for (int i = 0; i < 2; ++i) { (void) hipHostFree(stage_[i]); (void) hipEventDestroy(ev_stage_[i]); (void) hipEventDestroy(ev_w_[i]); (void) hipEventDestroy(ev_use_[i]); }
        rocblas_destroy_handle(h_);
        scratch_.clear(); w_.clear(); raw_.release(); vec_.release(); patch_.release();
        (void) hipStreamDestroy(su_); (void) hipStreamDestroy(st_);
        (void) hipSetDevice(prev);
    }
    int max_patches() const override { return d_.max_patches; }
    std::string info() const override {
        return "card " + std::to_string(dev_) + (res_ ? ", weights resident" : ", weights streamed");
    }
    // VRAM of either form
    static size_t need(const Desc & d, bool resident) {
        std::vector<Unit> us;
        units(d, us);
        size_t ub = 0, all = 0, n = 0;
        for (auto & u : us) { ub = std::max(ub, u.bytes); all += u.bytes; }
        for (size_t b : buf_sizes(d)) n += b;
        return n + ub + (resident ? all : 2 * ub) + patch_bytes(d) + ((size_t) 64 << 20);   // rocBLAS's own, the small vectors
    }
    // free VRAM that form is made at: beside its own a little for the others on the card
    static size_t room(const Desc & d, bool resident) { return need(d, resident) + std::min(spare(), (size_t) 256 << 20); }
    static size_t spare() { return (size_t) std::max(0, env_int("G9_VISION_SPARE_MB", 1024)) << 20; }

    void run(const GlimmerVisionGpuJob & j) override { if (d_.bf16_act) go<true>(j); else go<false>(j); }

private:
    struct Unit { std::vector<std::vector<GlimmerVisionGpuDesc::M>> g; std::vector<size_t> off; size_t bytes = 0; };   // GEMMs' weights; one of several matrices: concatenated N
    static void units(const Desc & d, std::vector<Unit> & u) {
        auto add = [&](std::vector<std::vector<GlimmerVisionGpuDesc::M>> g) {
            Unit x;
            for (auto & v : g) { x.off.push_back(x.bytes); for (auto & m : v) x.bytes += (size_t) m.K * m.N * 2; }
            x.g = std::move(g);
            u.push_back(std::move(x));
        };
        for (auto & L : d.layers) add({{L.q, L.k, L.v}, {L.o}, {L.up}, {L.down}});
        add({{d.mm0}, {d.mm1}});
        add({{d.mm2}});
    }
    enum { X, Y, QKV, Q, K, V, S, H, U, W, CS, PW, PH, SRC, PERM, NBUF };
    static constexpr int HG = 2;   // heads a softmax launch
    static size_t patch_bytes(const Desc & d) { return (size_t) 6 * d.patch * d.patch * d.D * 4; }
    static std::vector<size_t> buf_sizes(const Desc & d) {
        const size_t T = d.max_patches, D = d.D, n_out = T / 4, din = D * 4;
        const size_t N1 = d.mm0.N, N2 = d.mm1.N, N3 = d.mm2.N;
        std::vector<size_t> b(NBUF);
        const size_t PK = (size_t) 6 * d.patch * d.patch;   // floats a patch (two frames): its pixels go through U, its im2col row through QKV
        b[X] = b[Q] = b[K] = b[V] = T * D * 4; b[Y] = std::max(T * D, n_out * din) * 4; b[QKV] = T * std::max(3 * D, PK) * 4;
        b[S] = T * (T + 16) * HG * 4;   // score_ld(n) * n of any segment n <= T
        b[H] = std::max(T * D, n_out * N3) * 4; b[U] = std::max({T * d.F, n_out * std::max(N1, N2), T * PK}) * 4;
        for (size_t x : {3 * D * D, D * d.F, din * N1, N1 * N2, N2 * N3}) b[W] = std::max(b[W], x * 4);   // one matmul's weights
        b[CS] = (T + 2) * (D / d.NH / 4) * 8; b[PW] = b[PH] = b[SRC] = b[PERM] = T * 4;
        return b;
    }
    float * F(int i) { return scratch_[i].as<float>(); }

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

    // G9_VISION_PROF=1: ms by part, a wait behind each (stderr)
    enum { P_UP, P_PATCH, P_LN, P_MM, P_QKV, P_SCORE, P_SOFT, P_PV, P_GELU, P_WAIT, P_DOWN, NP };
    void mark(int c) {   // c < 0: print and start over
        static const bool on = env_int("G9_VISION_PROF", 0) != 0;
        if (!on) return;
        G9_CK(hipStreamSynchronize(st_));
        const auto t = std::chrono::steady_clock::now();
        if (c >= 0) prof_[c] += std::chrono::duration<double, std::milli>(t - tp_).count();
        tp_ = t;
        if (c < 0) { static const char * nm[NP] = {"copies in", "patch embedding", "norms", "matmuls", "qkv", "scores", "softmax", "p.v", "gelu", "weights", "copy out"};
            for (int i = 0; i < NP; ++i) { if (prof_[i] > 0) fprintf(stderr, "glimmer vision: GPU: %s %.1f ms\n", nm[i], prof_[i]); prof_[i] = 0; } }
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

    // y[t][D] = every token's heads, softmax(q k^T) v inside each window
    void attn(const std::vector<std::pair<int, int>> & segs, int T, float * y) {
        const int NH = d_.NH, D = d_.D, hd = D / NH;
        const float one = 1, zero = 0;
        for (auto & sg : segs) {
            const int o = sg.first, n = sg.second;
            const int ld = score_ld(n);
            const int64_t nn = (int64_t) n * ld;   // a head's scores
            for (int g0 = 0; g0 < NH; g0 += HG) {
                const int ng = std::min(HG, NH - g0);
                auto at = [&](int b, int g) { return F(b) + ((int64_t) (g0 + g) * T + o) * hd; };
                for (int g = 0; g < ng; ++g)   // s[query][key]
                    GL_RB(rocblas_sgemm(h_, rocblas_operation_transpose, rocblas_operation_none, n, n, hd, &one, at(K, g), hd, at(Q, g), hd, &zero, F(S) + g * nn, ld));
                mark(P_SCORE);
                k_glv_softmax<<<dim3(n, ng), 256, 0, st_>>>(F(S), n, ld);
                mark(P_SOFT);
                for (int g = 0; g < ng; ++g)
                    GL_RB(rocblas_sgemm(h_, rocblas_operation_none, rocblas_operation_none, hd, n, n, &one, at(V, g), hd, F(S) + g * nn, ld, &zero,
                                        y + (int64_t) o * D + (g0 + g) * hd, D));
                mark(P_PV);
            }
        }
    }

    template <bool R> void go(const GlimmerVisionGpuJob & j) {
        std::lock_guard<std::mutex> lk(mu_);
        const int T = j.T, D = d_.D, FF = d_.F, NH = d_.NH, hd = D / NH, NL = (int) d_.layers.size();
        if (T < 1 || T > d_.max_patches || j.n_pos > d_.max_patches + 2) throw std::runtime_error("glimmer vision: an image past the card's buffers");
        struct Dev { int prev = 0; Dev(int d) { G9_CK(hipGetDevice(&prev)); G9_CK(hipSetDevice(d)); } ~Dev() { (void) hipSetDevice(prev); } } dv(dev_);
        auto up = [&](int b, const void * p, size_t n) { G9_CK(hipMemcpyWithStream(scratch_[b].p, p, n, hipMemcpyHostToDevice, st_)); };
        const int P = d_.patch, PK = 6 * P * P;
        if (j.gw < 1 || T % j.gw) throw std::runtime_error("glimmer vision: not a whole grid of patches");
        const size_t plane = (size_t) T * P * P, frame = 3 * plane;   // floats
        mark(-1);
        up(U, j.f0, frame * 4);
        const bool still = !j.f1 || j.f1 == j.f0;
        if (!still) G9_CK(hipMemcpyWithStream(F(U) + frame, j.f1, frame * 4, hipMemcpyHostToDevice, st_));
        up(PERM, j.perm, (size_t) T * 4);
        up(H, j.pos, (size_t) T * D * 4);
        up(CS, j.cs, (size_t) j.n_pos * (hd / 4) * 8);
        up(PW, j.pos_w, (size_t) T * 4);
        up(PH, j.pos_h, (size_t) T * 4);
        up(SRC, j.src, (size_t) j.n_out * 4 * j.n_pool * 4);
        mark(P_UP);
        auto tap = [&](const std::string & name, const float * b, const float * bias, bool raster = false) {   // the CPU encoder's debug taps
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
        const std::vector<std::pair<int, int>> all = {{0, T}};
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
        for (int il = 0; il < NL; ++il) {
            const auto & v = lv_[il];
            const uint16_t * w = begin_unit(il);
            const Unit & un = units_[il];
            auto M = [&](int g) { return w + un.off[g] / 2; };
            mark(P_WAIT);
            ln(il ? h : nullptr, hb, v[0], v[1], y);
            if (il) tap("layer_out-" + std::to_string(il - 1), x, nullptr); else tap("layer_inp_normed-0", y, nullptr);
            mm(M(0), 3 * D, D, y, T, F(QKV));
            k_glv_qkv<<<T, 256, 0, st_>>>(F(QKV), v[2], v[3], v[4], scratch_[PW].as<int>(), scratch_[PH].as<int>(), scratch_[CS].as<float2>(), F(Q), F(K), F(V),
                                          1.0f / sqrtf((float) hd), T, D, hd);
            mark(P_QKV);
            attn(il == NL - 1 || (il + 1) % d_.sparse_factor == 0 ? all : j.segs, T, y);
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
        const size_t no = (size_t) n * N3;
        G9_CK(hipMemcpyWithStream(j.out, h, no * 4, hipMemcpyDeviceToHost, st_));
        mark(P_DOWN);
        mark(-1);
        for (size_t i = 0; i < no; ++i) if (!std::isfinite(j.out[i])) throw std::runtime_error("glimmer vision: not a finite number");
    }

    Desc d_;
    int dev_;
    bool res_;
    std::mutex mu_;
    hipStream_t st_ = nullptr, su_ = nullptr;
    rocblas_handle h_ = nullptr;
    std::vector<Unit> units_;
    std::vector<DevBuf> w_, scratch_;
    DevBuf raw_, vec_, patch_;
    char * stage_[2] = {};
    hipEvent_t ev_stage_[2] = {}, ev_w_[2] = {}, ev_use_[2] = {};
    int n_up_ = 0;
    std::vector<std::array<const float *, 10>> lv_;   // ln1 w b, bq bk bv bo, ln2 w b, bup bdown
    const float * pre_w_ = nullptr, * pre_b_ = nullptr, * post_w_ = nullptr, * post_b_ = nullptr;
};

} // namespace

std::unique_ptr<GlimmerVisionGpu> glimmer_vision_gpu_make(const GlimmerVisionGpuDesc & d, int dev, std::string & why) {
    int n_dev = 0, prev = 0;
    if (hipGetDeviceCount(&n_dev) != hipSuccess || dev < 0 || dev >= n_dev) { why = "no card " + std::to_string(dev); return nullptr; }
    auto bad = [](const GlimmerVisionGpuDesc::M & m) { return !m.bf16 || !m.data; };
    for (auto & L : d.layers) if (bad(L.q) || bad(L.k) || bad(L.v) || bad(L.o) || bad(L.up) || bad(L.down)) { why = "a weight matrix is not bf16"; return nullptr; }
    if (bad(d.mm0) || bad(d.mm1) || bad(d.mm2)) { why = "a projector matrix is not bf16"; return nullptr; }
    if (d.D % 256 || d.D > 8192 || d.n_merge != 2 || d.patch < 1 || !d.patch_w) { why = "an unknown shape"; return nullptr; }
    G9_CK(hipGetDevice(&prev));
    G9_CK(hipSetDevice(dev));
    const size_t room = device_free_bytes();
    const int want = env_int("G9_VISION_RESIDENT", -1);
    const bool res = want < 0 ? room >= GlvGpu::need(d, true) + GlvGpu::spare() : want != 0;
    std::unique_ptr<GlimmerVisionGpu> g;
    if (room < GlvGpu::room(d, res))
        why = std::to_string(GlvGpu::room(d, res) >> 20) + " MB needed, " + std::to_string(room >> 20) + " MB free on card " + std::to_string(dev);
    else g = std::make_unique<GlvGpu>(d, dev, res);
    G9_CK(hipSetDevice(prev));
    return g;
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
    return GlvGpu::room(d, env_int("G9_VISION_RESIDENT", 0) != 0);
}
