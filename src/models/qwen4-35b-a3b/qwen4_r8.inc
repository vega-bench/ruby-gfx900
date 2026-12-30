// Qwen4, one card, 1..5 consecutive positions. No new scratch or grid-wide waits.
static bool q4_r8_on() {
    static const char * const v = getenv("G9_R8_FUSE");
    static const bool on = v && !strcmp(v, "1");
    return on;
}

// The original pair launcher checks the type, packing and kernel availability.
// Equal cuts also give waves_for() the same logical shape on both sides.
static bool q4_r8_kv(const DevMat & k, const DevMat & v, const void * xq, float * ko, float * vo, hipStream_t st) {
    return k.L.cut == v.L.cut && k.L.K == Q4_E && k.L.N == 512 && k.L.n_mat == 1 && v.L.n_mat == 1 &&
           mv_q8_pair(k, xq, ko, v, xq, vo, st);
}

struct Q4R8Index {
    const float * kr;
    __half * ik;
    const float * kn;
    __half * ip;
    const int * pool_pos;
    int pbase, pos_off;
};

// One extra block per token writes the raw row. A closing row also owns the
// complete pool. Read only the old prefix from ik: new siblings in this grid
// can run in any order. Round each new member through half before adding it,
// including on replay after a rejected draft. In-VRAM KV only (no wrap).
__global__ void __launch_bounds__(256) k_q4_r8_prep(const float * qg, const float * kin, const float * vin,
        const float * qn, const float * kn, float * qout, float * gate, uint8_t * kc, uint8_t * vc,
        int nh, int nkv, int hd, float eps, RopeP rp, int p0, int p1, int p2, int p3, int q8, const int * pp, Q4R8Index ix) {
    if ((int) blockIdx.x < nh + nkv) {
        attn_prep_body(qg, kin, vin, qn, kn, qout, gate, kc, vc, nh, nkv, hd, eps, rp, p0, p1, p2, p3, q8, pp);
        return;
    }
    constexpr int DI = 128, P = 4;
    const int t = threadIdx.x, b = blockIdx.y, row = ix.pbase + b, j = row / P;
    if (t < DI) ix.ik[(int64_t) row * DI + t] = __float2half(ix.kr[b * DI + t]);
    if (row % P != P - 1) return;   // block-uniform

    // k_idx_pool's member order, wave tree, ascending wave sum and rotation.
    // The top two waves participate in both barriers, but never access a row.
    extern __shared__ float sh[];
    float m = 0.0f;
    if (t < DI) {
#pragma unroll
        for (int r = 0; r < P; ++r) {
            const int a = j * P + r;
            const __half x = a < ix.pbase ? ix.ik[(int64_t) a * DI + t] : __float2half(ix.kr[(a - ix.pbase) * DI + t]);
            m += __half2float(x);
        }
        m *= 1.0f / (float) P;
        float s = m * m;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
        if (t % 64 == 0) sh[DI + t / 64] = s;
    }
    __syncthreads();
    float xn = 0.0f;
    if (t < DI) {
        float s = 0.0f;
        for (int i = 0; i < DI / 64; ++i) s += sh[DI + i];
        xn = rsqrtf(s / DI + eps) * m * ix.kn[t];
        sh[t] = xn;
    }
    __syncthreads();
    if (t >= DI) return;
    float r = xn;
    const int half = rp.n_dims / 2;
    if (t < rp.n_dims) {
        const int i = t < half ? t : t - half;
        const int p = q4_index_position(ix.pool_pos ? ix.pool_pos + 4 * j : nullptr, j * P + ix.pos_off, i, rp);
        const float theta = p * powf(rp.theta_scale, (float) i);
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = sh[i], x1 = sh[i + half];
        r = t < half ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    ix.ip[q4_ipo(j, t)] = __float2half(r);
}

// Dense verify uses one partial buffer and chunk count per column. A single
// query or one QSA group uses z=0 with all of its rows packed together.
struct Q4R8Chunks { int n[5]; };
template <int GW>
__global__ void __launch_bounds__(GW * 64) k_q4_r8_combine(const float * part, const float * gate, float * out,
        block_q8_1 * q, int rows, Q4R8Chunks chunks, int64_t ps) {
    const int b = blockIdx.z, h = blockIdx.x, by = blockIdx.y;
    const int base = b * rows * 256;
    const float v = attn_combine_body<1, GW>(part + b * ps, gate + base, out + base, chunks.n[b], rows, h, by);
    // For QB=1, precisely wave 0 wrote this quarter. Each lane consumes its
    // own FP32 result and both 32-lane groups are complete (no LDS handoff).
    if (threadIdx.x < 64) {
        const int i = base + h * 256 + by * 64 + threadIdx.x;
        q8_1_store(v, q, i);
    }
}

static void q4_r8_combine(hipStream_t st, const float * part, const float * gate, float * out, void * q,
                          int rows, Q4R8Chunks chunks, int nz = 1, int64_t ps = 0) {
    const dim3 grid(rows, 4, nz);
    if (rows <= 48) k_q4_r8_combine<16><<<grid, 1024, 0, st>>>(part, gate, out, (block_q8_1 *) q, rows, chunks, ps);
    else k_q4_r8_combine<4><<<grid, 256, 0, st>>>(part, gate, out, (block_q8_1 *) q, rows, chunks, ps);
}
