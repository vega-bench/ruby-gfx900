// qwen4_rsgdn.inc (included by qwen35.hip just before Qwen35::layer_gdn, inside namespace g9): the one-column GDN decode head
// on the row split, its 128 state columns cut over P = 4 blocks (G9_RS_GDN_P4, default 1; 0: layer_gdn's k_gdn_head as before).
// Wave 10, two MI25s: g9-gen --mtp 0 decode 111.3 -> 113.1 tok/s (+1.6 %), check-n / graph check / KLD the same bits.
// Port of upstream rs_gdn.inc's k_rsg_head (9f2f84d, 53c6d11, 0c9d74b, 52a3c42, fd0bc28 / f6160c8) without its exchange:
//   - no J join: here G9_RS_KO cuts ssm_out by columns (rs_kcut), so each card's matvec reads its own heads' q8_1 rows and
//     rs_ksum adds the partial outputs; there is no k_rs_join before ssm_out to fold in, and no TsComm sequence number is used;
//   - no rs_gdn_ver / ver2 (the MTP verify's GDN, which broke --check-n upstream) and no P = 2 swap (SW): forward_n's
//     k_gdn_head_n / k_gdn_pf_* are unchanged.
//
// k_gdn_head runs one 512-thread block a v head: with the row split 16 blocks a card on 64 CUs, each block streaming its
// head's whole 128 x 128 state (64 KiB in, 64 KiB out) through one CU. Here (H = 16 a card, P = 4: 64 blocks, every CU busy):
//  - every block of a head repeats steps 1-3 (alpha / beta, conv + silu, l2norm: the same values from the same expressions);
//    only block 0 of the head writes the conv window;
//  - step 4 runs on the block's SV / P = 32 columns, each with k_gdn_head's lanes, order and formulas;
//  - the head's step outputs go through a global scratch (agent-scope stores, read back from L2); the last of its P blocks
//    to finish (a counter a head, which that block sets back to 0: decode-graphs.md rule 5) does step 5 (gated rms norm +
//    q8_1, and with yf the values unpacked for mv9 as k_gdn_pf_post writes them, G9_OUT_YF) exactly as k_gdn_head does.
// Bit-identical to k_gdn_head<128, BF, true> by construction: every number is computed by the same expression in the same order
// (qwen35.hip builds with -ffp-contract=off on gfx900); only which block computes it moves. Every global input is loaded at the
// start (k_gdn_head waits for the conv window, z and the norm weight until it gets to them): the same values.
//
// hipGraph (qwen4_graph.inc, G9_Q4_GRAPH): the grid is fixed (H P = 64 blocks); the conv ping-pong half comes from the pass's
// Q4Step::conv through QInt (k_gdn_head's par / half, its first statement), never a host argument; the counters reset
// themselves; their buffer (rsg_) is allocated and zeroed at load, so a capture allocates nothing; nothing on the host
// changes per token. No spin waits: blocks never wait for each other, so residency does not matter.

static bool rs_gdn_p4_on() {
    static const bool on = !getenv("G9_RS_GDN_P4") || atoi(getenv("G9_RS_GDN_P4")) != 0;
    return on;
}
constexpr int RSG_P = 4, RSG_H = 16, RSG_CNT = 64;   // blocks a head, heads a card, counter slots a layer

template <int SV, int BF, int P>
__global__ void __launch_bounds__(512) k_rsg_head(const block_q8_1 * __restrict__ xq, const float * __restrict__ xf, const uint8_t * __restrict__ wa,
        const uint8_t * __restrict__ wb, int nbE, int64_t rowb, const float * __restrict__ dt, const float * __restrict__ sa,
        const float * __restrict__ qkv, const float * __restrict__ sin, float * __restrict__ sout, const float * __restrict__ cw,
        int key_dim, float * __restrict__ S, const float * __restrict__ z, const float * __restrict__ nw,
        float * __restrict__ y, block_q8_1 * __restrict__ yq, int Hk, float eps, float scale, float * __restrict__ sog, unsigned * __restrict__ cnt,
        float * __restrict__ yf, int lpb, QInt<&Q4Step::conv> par, int64_t half) {
    // half > 0 (a decode graph's pass): sin and sout are the conv state's first half, par (0 / 1) the half that holds the window
    { const int p = par.get(); sin += p * half; sout += (p ^ 1) * half; }
    static_assert(P > 1 && SV % P == 0, "k_rsg_head: a column split");
    __shared__ float sq[SV], sk[SV], sv[SV], so[SV], red[16], gb[2], rab[8], rl[8];
    __shared__ int last;
    const int h = blockIdx.x / P, pc = blockIdx.x % P;
    const int t = threadIdx.x, hk = h % Hk, wv = t / 64;
    constexpr int LPC = 16, CPP = 512 / LPC, CPB = SV / P, RPL = SV / LPC, NP = CPB / CPP;
    static_assert(CPB % CPP == 0, "a block's columns: whole passes");
    const int cb = pc * CPB;
    // the block's state rows (step 4's), loaded first: in flight during steps 1-3
    float mm[NP][RPL];
#pragma unroll
    for (int pp = 0; pp < NP; ++pp) {
        const float * row = S + ((int64_t) h * SV + cb + pp * CPP + t / LPC) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) mm[pp][r] = row[r * LPC + t % LPC];
    }
    // everything else the block reads, loaded up front as well: the conv window and weights, z and the norm weight, dt and a
    constexpr int KCC = 4;   // conv width (rsg_head checks ssm_conv == 4)
    const int cpart = t / SV, cj = t % SV;
    const int ch = cpart == 0 ? hk * SV + cj : cpart == 1 ? key_dim + hk * SV + cj : 2 * key_dim + h * SV + cj;
    float win[KCC], cwv[KCC];
    if (t < 3 * SV) {
#pragma unroll
        for (int i = 0; i < KCC - 1; ++i) win[i] = sin[ch * (KCC - 1) + i];
        win[KCC - 1] = qkv[ch];
#pragma unroll
        for (int i = 0; i < KCC; ++i) cwv[i] = g9_nt_load((const Q4G float *) (cw + ch * KCC + i));
    }
    const float zz = t < SV ? z[h * SV + t] : 0.0f, nwt = t < SV ? nw[t] : 0.0f;
    const float dth = dt[h], sah = sa[h];
    // 1. alpha (threads 0..255), beta (threads 256..511): gdn_head_body's step 1 (nontemporal weight loads; xf/xq stay cached)
    {
        const int i = t & 255;
        float p = 0.0f;
        if constexpr (BF == 2) {
            typedef float rsg_f2 __attribute__((ext_vector_type(2)));
            const float * w = (const float *) ((t < 256 ? wa : wb) + (int64_t) h * rowb);
            for (int j = 2 * i; j < 32 * nbE; j += 512) { const rsg_f2 u = g9_nt_load((const Q4G rsg_f2 *) (w + j)); p += u.x * xf[j] + u.y * xf[j + 1]; }
        } else if constexpr (BF) {
            const uint8_t * w = (t < 256 ? wa : wb) + (int64_t) h * rowb;
            for (int j = 2 * i; j < 32 * nbE; j += 512) {
                const uint32_t u = g9_nt_load((const Q4G uint32_t *) (w + 2 * j));
                p += __uint_as_float(u << 16) * xf[j] + __uint_as_float(u & 0xFFFF0000u) * xf[j + 1];
            }
        } else if (i < nbE) {
            typedef uint32_t rsg_u4 __attribute__((ext_vector_type(4), aligned(4)));
            const uint8_t * w = (t < 256 ? wa : wb) + (int64_t) h * rowb + (int64_t) i * 34;
            __half_raw hr; hr.x = g9_nt_load((const Q4G uint16_t *) w);
            const float d8_0 = __half2float(__half(hr));
            const g9_u4_a2 w0 = g9_nt_load_u4_a2(w + 2), w1 = g9_nt_load_u4_a2(w + 18);
            const rsg_u4 y0 = *(const rsg_u4 *) xq[i].qs, y1 = *(const rsg_u4 *) (xq[i].qs + 16);
            int sumi = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) sumi = g9_sdot4((int) w0[k], (int) y0[k], sumi, false);
#pragma unroll
            for (int k = 0; k < 4; ++k) sumi = g9_sdot4((int) w1[k], (int) y1[k], sumi, false);
            p = d8_0 * __low2float(xq[i].ds) * (float) sumi;
        }
        p = g9_sum64(p);
        if ((t & 63) == 0) rab[wv] = p;
    }
    // 2. conv + silu (the window written by the head's block 0 only); 3. l2norm's sums straight from the conv output (the values
    // gdn_head_body reads back from sq / sk: thread t < 2 SV holds q[t] or k[t - SV] itself). Two barriers instead of six.
    float v = 0.0f;
    if (t < 3 * SV) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < KCC; ++i) s += win[i] * cwv[i];
        const float o = s / (1.0f + expf(-s));
        if (cpart == 2) sv[cj] = o; else v = o;
        if (pc == 0 && (cpart == 2 || h < Hk)) {
#pragma unroll
            for (int i = 0; i < KCC - 1; ++i) sout[ch * (KCC - 1) + i] = win[i + 1];
        }
    }
    {
        const float s = g9_sum64(v * v);
        if ((t & 63) == 0) rl[wv] = s;
    }
    g9_lsync();
    if (t == 0 || t == 256) {
        float s = 0.0f;
        for (int w = t / 64; w < t / 64 + 4; ++w) s += rab[w];
        if (t == 0) { const float x = s + dth; const float sp = x > 20.0f ? x : log1pf(expf(x)); gb[0] = sp * sah; }
        else gb[1] = 1.0f / (1.0f + expf(-s));
    }
    if (t < 2 * SV) {
        const int b0 = t < SV ? 0 : SV / 64;
        float ss = 0.0f;
        for (int i = 0; i < SV / 64; ++i) ss += rl[b0 + i];
        const float sc = rsqrtf(ss / SV + eps / SV);
        const float r = (v * sc) * (1.0f / sqrtf((float) SV));
        if (t < SV) sq[t] = r; else sk[t - SV] = r;
    }
    g9_lsync();
    // 4. the step on this block's columns: 16 lanes a column, 32 columns a pass (gdn_head_body's lanes, order and formulas)
    {
        static_assert(LPC == 16, "k_rsg_head: g9_sum16 expects 16 lanes per column");
        const float eg = expf(gb[0]), be = gb[1];
        const int lc = t % LPC;
#pragma unroll
        for (int pp = 0; pp < NP; ++pp) {
            const int col = cb + pp * CPP + t / LPC;
            float m[RPL];
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) m[r] = mm[pp][r];
#pragma unroll
            for (int r = 0; r < RPL; ++r) kv += m[r] * sk[r * LPC + lc];
            kv = g9_sum16(kv);
            const float delta = (sv[col] - eg * kv) * be;
            float at = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) { m[r] = eg * m[r] + sk[r * LPC + lc] * delta; at += m[r] * sq[r * LPC + lc]; }
            at = g9_sum16(at);
            if (lc == 0) __hip_atomic_store(sog + h * SV + col, at * scale, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#pragma unroll
            for (int r = 0; r < RPL; ++r) mm[pp][r] = m[r];   // stored after the count below
        }
    }
    // the head's last block to get here does step 5 on all SV outputs
    __threadfence();
    __syncthreads();
    if (t == 0) {
        const unsigned o = __hip_atomic_fetch_add(cnt + h, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        last = o == (unsigned) (P - 1);
        if (last) __hip_atomic_store(cnt + h, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);   // rule 5: ready for the next pass
    }
#pragma unroll
    for (int pp = 0; pp < NP; ++pp) {   // the new state, written while the count is in flight (this block's columns only)
        float * row = S + ((int64_t) h * SV + cb + pp * CPP + t / LPC) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) row[r * LPC + t % LPC] = mm[pp][r];
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (t < SV) so[t] = __hip_atomic_load(sog + h * SV + t, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);   // from L2, never a stale L1 line
    __syncthreads();
    // 5. gated rms norm + q8_1: gdn_head_body's step 5 (yf: k_gdn_pf_post's unpacked copy for ssm_out's mv9, column 0)
    {
        static_assert(SV % 64 == 0, "k_rsg_head: g9_max32/g9_sum32 expect whole active waves");
        const float v = t < SV ? so[t] : 0.0f;
        const float s = g9_sum64(v * v);
        if ((t & 63) == 0) red[wv] = s;
        g9_lsync();
        if (t < SV) {
            float ss = 0.0f;
            for (int i = 0; i < SV / 64; ++i) ss += red[i];
            const float sc = rsqrtf(ss / SV + eps);
            const float yi = (sc * v * nwt) * gdn_gate(zz);
            const int i = h * SV + t;
            y[i] = yi;
            if (yq) {
                const float amax = g9_max32(fabsf(yi));
                const float d = amax / 127.0f;
                const int8_t q = amax == 0.0f ? 0 : roundf(yi / d);
                const int sum = g9_sum32(q);
                block_q8_1 * bq = yq + i / 32;
                bq->qs[i % 32] = q;
                const __half2 ds = make_half2(d, d * sum);
                if (i % 32 == 0) bq->ds = ds;
                if (yf) {
                    float * o = yf + (size_t) (i / 32) * lpb * 16;
                    o[(lpb & 1 ? 16 : 32) + t % 32] = (float) (int) q;   // mv9_v0(lpb), column 0
                    if (t % 32 == 0) o[0] = __half2float(ds.x);
                }
            }
        }
    }
}

// the counters (RSG_CNT a layer, one a head) and the heads' step outputs, at load: a decode graph's capture allocates nothing.
// The counters are 0 between launches (the last block of a head sets its own back).
void Qwen35::rsg_alloc() {
    const QwenConfig & c = c_;
    if (!rs_gdn_p4_on() || !rs_ || !c.qwen4 || c.ssm_v_heads != RSG_H || c.ssm_state != 128) return;
    const size_t n = (size_t) c.n_layer_all * RSG_CNT * 4 + (size_t) RSG_H * c.ssm_state * 4;
    rsg_.alloc(n);
    G9_CK(hipMemset(rsg_.p, 0, n));
}

// layer il's one-column GDN decode head (layer_gdn's fused branch, whose conditions hold: row-layout alpha / beta of q8_0 /
// bf16 / f32, SV 128); out_gdn follows as for k_gdn_head. False: not applicable, nothing launched (k_gdn_head follows).
bool Qwen35::rsg_head(int il, float * zp) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, H = c.ssm_v_heads, Hk = c.ssm_k_heads, SV = c.ssm_state;
    if (!rsg_.p || !rs_ || !comm_ || split_ || !c.qwen4 || H != RSG_H || SV != 128 || c.ssm_conv != 4 || il < 0 || il >= c.n_layer_all) return false;
    static const bool gpf = !getenv("G9_GDN_PF") || atoi(getenv("G9_GDN_PF")) != 0;
    if (!gpf) return false;   // G9_GDN_PF=0 asks for k_gdn_head's late state loads
    const DevMat & Wa = M(L(il, "ssm_alpha.weight")), & Wb = M(L(il, "ssm_beta.weight"));
    const bool fbf = Wa.L.type == GGML_TYPE_BF16 && Wb.L.type == GGML_TYPE_BF16, ff32 = Wa.L.type == GGML_TYPE_F32 && Wb.L.type == GGML_TYPE_F32;
    unsigned * cnt = (unsigned *) rsg_.p + (size_t) il * RSG_CNT;
    float * sog = (float *) ((char *) rsg_.p + (size_t) c.n_layer_all * RSG_CNT * 4);
    float * yf = nullptr;
    int lpb = 0;
    const bool fq8 = q4_fuse_q8_on();
#ifdef G9_GFX900
    // G9_OUT_YF: layer_gdn_n's condition at one column (mv9_q8_on wants 3 or more today, so this stays off: mv_q8 reads q8b_)
    const DevMat & Wo = M(L(il, "ssm_out.weight"));
    if (fq8 && out_yf_on() && Wo.L.K == H * SV && mv9_q8_on(Wo, 1)) { m9_.alloc(); yf = m9_.yf.as<float>(); lpb = mv9_lpb(1); m9_.pre = Mv9Buf::tag(q8b_.p, H * SV, 1); }
#endif
    const size_t half = (size_t) c.conv_dim() * (c.ssm_conv - 1);
    float * cs = conv_[il].as<float>();
    const int p = n_past_ & 1;
    auto * kern = ff32 ? k_rsg_head<128, 2, RSG_P> : fbf ? k_rsg_head<128, 1, RSG_P> : k_rsg_head<128, 0, RSG_P>;
    kern<<<H * RSG_P, 512, 0, st_>>>((const block_q8_1 *) q8_.p, xn_.as<float>(), Wa.mat(0), Wb.mat(0), E / 32, (int64_t) Wa.L.row_bytes,
        Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkv_.as<float>(), q4g_on() ? cs : cs + p * half, q4g_on() ? cs : cs + (p ^ 1) * half,
        Vv(L(il, "ssm_conv1d.weight")), c.key_dim(), ssm_[il].as<float>(), zp, Vv(L(il, "ssm_norm.weight")), gn_.as<float>(),
        fq8 ? (block_q8_1 *) q8b_.p : nullptr, Hk, c.eps, 1.0f / sqrtf((float) SV), sog, cnt, yf, lpb, q4g_v<&Q4Step::conv>(), q4g_on() ? (int64_t) half : 0);
    return true;
}
