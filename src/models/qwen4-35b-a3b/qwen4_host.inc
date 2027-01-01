// qwen4exp host side: the Qwen35 members used when QwenConfig::qwen4 (Qwen4-35B-A3B), included at the end of qwen35.hip
// (inside namespace g9). DRAFT on qwen4-draft: not compiled or run yet; scratch/v11/qwen4-bringup.md has the steps,
// the test plan and the open questions. Kernels: qwen4.inc.
//
// Per token: R = hc copies of the embedding; per layer: [PLE at ple_layer] mixer -> GDN / QSA -> combine -> mixer ->
// MoE -> combine; h (the MTP input) = R; the final mixer output_hc_* -> lm head. Phase 1 runs the attention layers dense,
// which is upstream's QSA exactly while a token sees at most idx_topk / idx_pool complete blocks (<= 2051 tokens).

static const char * q4_lm(const GGUFFile & f) { return f.find("output.weight") ? "output.weight" : "token_embd.weight"; }

// hinj_ holds two halves (the fused mixer reads the previous inject from one and writes the new one to the other); the
// half with the latest inject
float * Qwen35::q4_inj() { return hinj_.as<float>() + (size_t) hinj_p_ * (hinj_.n / 8); }

// G9_HC_FUSE (default 1): the 2-launch mixer (k_q4_hcdown + k_q4_hcup) where it applies; 0: the 5-launch one.
// G9_HC_DM: down split-K partials a stream (default 3: 12 partials)
static bool q4_hc_fuse() { static const bool on = !getenv("G9_HC_FUSE") || atoi(getenv("G9_HC_FUSE")) != 0; return on; }
static bool q4_hc_b() { static const bool on = !getenv("G9_HC_B") || atoi(getenv("G9_HC_B")) != 0; return on; }   // q4-slotsmax
// the kernels that read a weight once for all columns: a decode_batch step's and (G9_VERIFY_B, default 1) the MTP verify's
static bool q4_cols() { static const bool v = !getenv("G9_VERIFY_B") || atoi(getenv("G9_VERIFY_B")) != 0; return v || g_q4_slots; }
static int q4_hc_dm() { static const int m = getenv("G9_HC_DM") ? std::max(1, std::min(4, atoi(getenv("G9_HC_DM")))) : 3; return m; }
// most columns k_hcfn takes (G9_HC_FN): from 4 (two cards) or 5 the split launches are faster (MI50); gfx900, with k_hcfn's
// column loop rolled: k_hcfn up to 8 (UD-Q4_K_XL, two MI25s, MTP auto code 146.3 -> 147.5 tok/s, 3 runs each), and up to
// NMAX (16: the second norm pass on 4 blocks) for the wider lookup verifies
static int q4_hc_fn() {
    static const int fn = getenv("G9_HC_FN") ? atoi(getenv("G9_HC_FN")) : [] {
        int d = 0; hipDeviceProp_t pr; G9_CK(hipGetDevice(&d)); G9_CK(hipGetDeviceProperties(&pr, d));
        return strncmp(pr.gcnArchName, "gfx900", 6) == 0 ? (int) Qwen35::NMAX : 3;
    }();
    return fn;
}

// set around an attention / GDN layer's mixer (q4_body): the layer's first matvecs are an mv9 launch on its output, so k_hcw / k_hcx also
// write the q8_1 values unpacked (Mv9Buf::yf), and mv9 skips its k_mv9_y launch. G9_HC_YF=0: off
static thread_local bool g_q4_yf = false;
static bool q4_yf_on() { static const bool on = !getenv("G9_HC_YF") || atoi(getenv("G9_HC_YF")) != 0; return on; }

// columns from which the row split cuts the mixers' columns between the cards (hc_pre); 0: never
static int q4_hc_cs() {
    static const int cs = getenv("G9_HC_CS") ? atoi(getenv("G9_HC_CS")) : [] {
        int d = 0; hipDeviceProp_t pr; G9_CK(hipGetDevice(&d)); G9_CK(hipGetDeviceProperties(&pr, d));
        return strncmp(pr.gcnArchName, "gfx900", 6) == 0 ? 5 : 0;
    }();
    return cs;
}

// G9_HC_W (gfx900 default: 4): up to this many columns on a card k_hcw (two groups of waves a block); 0: k_q4_hcf / k_hcfn
static int q4_hc_w() {
    static const int w = getenv("G9_HC_W") ? atoi(getenv("G9_HC_W")) : [] {
        int d = 0; hipDeviceProp_t pr; G9_CK(hipGetDevice(&d)); G9_CK(hipGetDeviceProperties(&pr, d));
        return strncmp(pr.gcnArchName, "gfx900", 6) == 0 ? 4 : 0;
    }();
    return w;
}
// G9_HC_X=0: k_hcfn for 5 .. 8 columns a card (9 .. 16 a pass; wider passes then take the C-column launches)
static bool q4_hc_x() { static const bool on = !getenv("G9_HC_X") || atoi(getenv("G9_HC_X")) != 0; return on && q4_hc_w() >= 4; }

static const void * q4_hcx_kern(int n) {
    switch (n) {
        case 4: return (const void *) k_hcx<4>; case 5: return (const void *) k_hcx<5>; case 6: return (const void *) k_hcx<6>;
        case 7: return (const void *) k_hcx<7>; case 8: return (const void *) k_hcx<8>; case 9: return (const void *) k_hcx<9>;
        case 10: return (const void *) k_hcx<10>; case 11: return (const void *) k_hcx<11>; case 12: return (const void *) k_hcx<12>;
        default: return nullptr;
    }
}
static const void * q4_hcw_kern(int n) {
    switch (n) {
        case 1: return (const void *) k_hcw<1>; case 2: return (const void *) k_hcw<2>;
        case 3: return (const void *) k_hcw<3>; case 4: return (const void *) k_hcw<4>;
        default: return nullptr;
    }
}
static const void * q4_hcfn_kern(int n) {
    switch (n) {
        case 2: return (const void *) k_hcfn<2>; case 3: return (const void *) k_hcfn<3>; case 4: return (const void *) k_hcfn<4>;
        case 5: return (const void *) k_hcfn<5>; case 6: return (const void *) k_hcfn<6>; case 7: return (const void *) k_hcfn<7>;
        case 8: return (const void *) k_hcfn<8>; case 9: return (const void *) k_hcfn<9>; case 10: return (const void *) k_hcfn<10>;
        case 11: return (const void *) k_hcfn<11>; case 12: return (const void *) k_hcfn<12>; case 13: return (const void *) k_hcfn<13>;
        case 14: return (const void *) k_hcfn<14>; case 15: return (const void *) k_hcfn<15>; case 16: return (const void *) k_hcfn<16>;
        default: return nullptr;
    }
}
static const void * q4_r6_kern(int nt, bool inject) {
    if (!inject) return (const void *) k_q4_r6_hc<1, false>;
    if (nt == 1) return (const void *) k_q4_r6_hc<1, true>;
    if (nt == 2) return (const void *) k_q4_r6_hc<2, true>;
    return (const void *) k_q4_r6_hc<3, true>;
}

// Residency-checked mixer plan for nt > 1 columns, shared by hc_pre and q4_body (G9_HC_OWN).
static CoopHcPlan q4_hc_plan(int nt, bool rs, const TsComm * comm, int dev) {
    const int cs = q4_hc_cs(), hcw = q4_hc_w();
    const bool split_cs = cs >= 4 && nt >= cs && rs && comm && comm->n == 2;
    const int n0 = split_cs ? (nt + 1) / 2 : nt;
    const int n1 = split_cs ? nt - n0 : nt;
    const int d0 = split_cs ? comm->dev[0] : dev;
    const int d1 = split_cs ? comm->dev[1] : dev;
    const bool x_ok = q4_hc_x() && split_cs && nt > 8 && n0 >= 4 && n0 <= 12 && n1 >= 4 && n1 <= 12 &&
                      coop_max_resident(d0, q4_hcx_kern(n0), 512) >= 64 &&
                      coop_max_resident(d1, q4_hcx_kern(n1), 512) >= 64;
    const bool w0 = n0 >= 1 && n0 <= hcw && n0 <= 4 && (!split_cs || n1 <= 7) &&
                    coop_max_resident(d0, q4_hcw_kern(n0), 512) >= 60;
    const bool fn0 = n0 >= 2 && n0 <= 16 && coop_max_resident(d0, q4_hcfn_kern(n0), 256) >= 60;
    const bool w1 = split_cs && n1 >= 1 && n1 <= hcw && n1 <= 4 && n0 <= 7 &&
                    coop_max_resident(d1, q4_hcw_kern(n1), 512) >= 60;
    const bool fn1 = split_cs && n1 >= 2 && n1 <= 16 && coop_max_resident(d1, q4_hcfn_kern(n1), 256) >= 60;
    return coop_hc_plan(nt, split_cs, x_ok, w0, fn0, w1, fn1);
}

// Pre-populate the cooperative occupancy cache at model load so forward passes and HIP graph
// captures never issue hipOccupancyMaxActiveBlocksPerMultiprocessor or hipSetDevice().
void Qwen35::q4_coop_warmup() {
    if (!c_.qwen4) return;
    auto warm_dev = [](int dev) {
        static const void * const kffn[] = {
            (const void *) rs::k_ffn<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>,
            (const void *) rs::k_ffn<GGML_TYPE_Q8_0, GGML_TYPE_Q6_K>,
            (const void *) rs::k_ffn<GGML_TYPE_Q6_K, GGML_TYPE_Q8_0>,
            (const void *) rs::k_ffn<GGML_TYPE_Q4_K, GGML_TYPE_Q5_K>,
            (const void *) rs::k_ffn<GGML_TYPE_Q4_K, GGML_TYPE_Q6_K>,
            (const void *) rs::k_ffn<GGML_TYPE_Q5_K, GGML_TYPE_Q5_K>,
            (const void *) rs::k_ffn<GGML_TYPE_Q5_K, GGML_TYPE_Q6_K>,
            (const void *) rs::k_ffn<GGML_TYPE_Q5_K, GGML_TYPE_Q8_0>,
            (const void *) rs::k_ffn<GGML_TYPE_Q5_K, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0>,
            (const void *) rs::k_ffn<GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0>,
            (const void *) rs::k_ffn<GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>,
            (const void *) rs::k_ffn<GGML_TYPE_Q6_K, GGML_TYPE_Q6_K>,
        };
        static const void * const kffm[] = {
            (const void *) rs::k_ffm<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 1>, (const void *) rs::k_ffm<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 2>, (const void *) rs::k_ffm<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 3>,
            (const void *) rs::k_ffm<GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, 1>, (const void *) rs::k_ffm<GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, 2>, (const void *) rs::k_ffm<GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, 3>,
            (const void *) rs::k_ffm<GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, 1>, (const void *) rs::k_ffm<GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, 2>, (const void *) rs::k_ffm<GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, 3>,
            (const void *) rs::k_ffm<GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, 1>, (const void *) rs::k_ffm<GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, 2>, (const void *) rs::k_ffm<GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, 3>,
            (const void *) rs::k_ffm<GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, 1>, (const void *) rs::k_ffm<GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, 2>, (const void *) rs::k_ffm<GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, 3>,
            (const void *) rs::k_ffm<GGML_TYPE_Q5_K, GGML_TYPE_Q5_K, 1>, (const void *) rs::k_ffm<GGML_TYPE_Q5_K, GGML_TYPE_Q5_K, 2>, (const void *) rs::k_ffm<GGML_TYPE_Q5_K, GGML_TYPE_Q5_K, 3>,
            (const void *) rs::k_ffm<GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, 1>, (const void *) rs::k_ffm<GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, 2>, (const void *) rs::k_ffm<GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, 3>,
            (const void *) rs::k_ffm<GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, 1>, (const void *) rs::k_ffm<GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, 2>, (const void *) rs::k_ffm<GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, 3>,
            (const void *) rs::k_ffm<GGML_TYPE_Q5_K, GGML_TYPE_Q5_K, 1, GGML_TYPE_Q8_0>, (const void *) rs::k_ffm<GGML_TYPE_Q5_K, GGML_TYPE_Q5_K, 2, GGML_TYPE_Q8_0>, (const void *) rs::k_ffm<GGML_TYPE_Q5_K, GGML_TYPE_Q5_K, 3, GGML_TYPE_Q8_0>,
            (const void *) rs::k_ffm<GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, 1, GGML_TYPE_Q8_0>, (const void *) rs::k_ffm<GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, 2, GGML_TYPE_Q8_0>, (const void *) rs::k_ffm<GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, 3, GGML_TYPE_Q8_0>,
            (const void *) rs::k_ffm<GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, 1, GGML_TYPE_Q8_0>, (const void *) rs::k_ffm<GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, 2, GGML_TYPE_Q8_0>, (const void *) rs::k_ffm<GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, 3, GGML_TYPE_Q8_0>,
            (const void *) rs::k_ffm<GGML_TYPE_Q6_K, GGML_TYPE_Q6_K, 1>, (const void *) rs::k_ffm<GGML_TYPE_Q6_K, GGML_TYPE_Q6_K, 2>, (const void *) rs::k_ffm<GGML_TYPE_Q6_K, GGML_TYPE_Q6_K, 3>,
        };
        static const void * const kffm1c[] = {
            (const void *) rs::k_ffm_1c<GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, 1>, (const void *) rs::k_ffm_1c<GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, 2>, (const void *) rs::k_ffm_1c<GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, 3>,
            (const void *) rs::k_ffm_1c<GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, 1>, (const void *) rs::k_ffm_1c<GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, 2>, (const void *) rs::k_ffm_1c<GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, 3>,
            (const void *) rs::k_ffm_1c<GGML_TYPE_Q5_K, GGML_TYPE_Q5_K, 1>, (const void *) rs::k_ffm_1c<GGML_TYPE_Q5_K, GGML_TYPE_Q5_K, 2>, (const void *) rs::k_ffm_1c<GGML_TYPE_Q5_K, GGML_TYPE_Q5_K, 3>,
            (const void *) rs::k_ffm_1c<GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, 1>, (const void *) rs::k_ffm_1c<GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, 2>, (const void *) rs::k_ffm_1c<GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, 3>,
        };
        for (const void * k : kffn) (void) coop_max_resident(dev, k, rs::BT);
        for (const void * k : kffm) (void) coop_max_resident(dev, k, rs::BT);
        for (const void * k : kffm1c) (void) coop_max_resident(dev, k, rs::BT);
        for (int n = 4; n <= 12; ++n) (void) coop_max_resident(dev, q4_hcx_kern(n), 512);
        for (int n = 1; n <= 4; ++n) (void) coop_max_resident(dev, q4_hcw_kern(n), 512);
        for (int n = 2; n <= 16; ++n) (void) coop_max_resident(dev, q4_hcfn_kern(n), 256);
        (void) coop_max_resident(dev, (const void *) k_q4_hcf<3>, 256);
        (void) coop_max_resident(dev, (const void *) k_q4_router_b, 256);
        (void) coop_max_resident(dev, (const void *) k_q4_router_r5<false>, 256);
        (void) coop_max_resident(dev, (const void *) k_q4_router_r5<true>, 256);
        (void) coop_max_resident(dev, q4_r6_kern(1, false), 256);
        for (int n = 1; n <= 3; ++n) (void) coop_max_resident(dev, q4_r6_kern(n, true), 256);
    };
    if (comm_ && comm_->n == 2) {
        warm_dev(comm_->dev[0]);
        if (comm_->dev[1] != comm_->dev[0]) warm_dev(comm_->dev[1]);
    } else if (!stages_.empty()) {
        for (const auto & sg : stages_) if (sg) warm_dev(sg->dev);
    } else {
        warm_dev(coop_dev_);
    }
}

void Qwen35::hc_pre(const std::string & p, float * R, int nt, bool inject, const float * bo) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, HW = c.hcw(), RK = c.hc_rank;
    const std::string dn = p + (inject ? "down_inject.weight" : "down.weight");
    const DevMat & Wd = M(dn), & Wu = M(p + "up.weight");
    const int NL = (int) Wd.L.N;   // rank (+ hc inject rows)
#ifdef G9_GFX900
    m9_.pre = 0;   // q8_ is written below
#endif
    static const bool slow = getenv("G9_HC_SLOW") != nullptr;   // A/B: the 8-launch mixer
    if (!slow && q4_hc_fuse() && nt <= mv_cols_ && E == Q4_E && c.hc == Q4_HC && RK == Q4_RK && NL == RK + (inject ? c.hc : 0) &&
        Wd.L.type == GGML_TYPE_Q8_0 && Wu.L.type == GGML_TYPE_Q8_0 && !Wd.L.row && !Wu.L.row && Wd.L.K == HW && Wd.L.nsb_full == HW / 64 &&
        Wd.L.rem == 0 && Wu.L.K == RK && Wu.L.N == HW && Wu.L.nsb_full == RK / 64 && Wu.L.rem == 0) {
        const int m = q4_hc_dm();
        const int64_t ps = (int64_t) nt * NL;
        float * io = q4_inj(), * inw = hinj_.as<float>() + (size_t) (hinj_p_ ^ 1) * (hinj_.n / 8);
        const float * nw = Vv(p + "norm.weight");
        // hcc_ (decode_batch): columns a block (weights read once for them); 1 everywhere else
        const int Cw = nt > 1 ? std::min(hcc_, nt) : 1, C = Cw >= 8 ? 8 : Cw >= 4 ? 4 : Cw >= 2 ? 2 : 1, nz = (nt + C - 1) / C;
        const dim3 gd((unsigned) Wd.L.n_rg, 4 * m, nz), gu(E / 64, nz);
        float * hl = hli_.as<float>(), * sc = hxn_.as<float>(), * xo = xn_.as<float>();
        block_q8_1 * qo = (block_q8_1 *) q8_.p;
        float * inn = inject ? inw : nullptr;
#define Q4_HC_CASE(M_, C_) \
            k_q4_hcdown<M_, C_><<<gd, 256, 0, st_>>>(Wd.mat(0), Wd.L.rg_bytes, R, bo, io, nw, hl, ps, NL, sc, c.eps, nt); \
            k_q4_hcup<4 * M_, C_><<<gu, 256, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hl, ps, NL, R, bo, io, inn, nw, sc, xo, qo, nt);
#define Q4_HC_M(M_) case M_: if (C >= 8) { Q4_HC_CASE(M_, 8) } else if (C >= 4) { Q4_HC_CASE(M_, 4) } else if (C >= 2) { Q4_HC_CASE(M_, 2) } \
                             else { Q4_HC_CASE(M_, 1) } break;
        // G9_HC_P=2: nt > 1 columns side by side, 2 a block (k_q4_hcdown_p / k_q4_hcup_p; each column's numbers are C = 1's)
        static const int hp = getenv("G9_HC_P") ? atoi(getenv("G9_HC_P")) : 0;
        const int hcw = q4_hc_w();
        // the launch for n columns from c0, X: the column split (off: {}); G9_HCF_TS (debug): times since each block's start
        // hx: k_hcx (64 blocks, 4 .. 12 columns)
        auto run_w = [&](int n, int c0, const HcCs & X, bool hx = false) {
            HcwArgs A{};
            A.Wd = Wd.mat(0); A.Wu = Wu.mat(0); A.rg = Wd.L.rg_bytes; A.rgu = Wu.L.rg_bytes;
            A.R = R + (size_t) c0 * Q4_HC * E; A.bo = bo ? bo + (size_t) c0 * E : nullptr; A.inj = io + (size_t) c0 * Q4_HC; A.inj_new = inn + (size_t) c0 * Q4_HC;
            A.w = nw; A.part = hl; A.ps = (int64_t) n * NL; A.NL = NL; A.scb = sc; A.eps = c.eps; A.xo = xo + (size_t) c0 * E; A.qo = qo + (size_t) c0 * (E / 32);
            A.yr = (uint32_t *) hgate_.p;
#ifdef G9_GFX900
            if (g_q4_yf) {
                m9_.alloc();
                A.yf = m9_.yf.as<float>(); A.lpb = mv9_lpb(nt); A.t0 = c0;
                m9_.pre = Mv9Buf::tag(q8_.p, E, nt);
            }
#endif
            static const bool ton = getenv("G9_HCF_TS") != nullptr;
            static const long tev = ton && atoi(getenv("G9_HCF_TS")) > 1 ? atoi(getenv("G9_HCF_TS")) : 8000;
            static unsigned long long * tb[16][3][13] = {};
            static long tn[16][3][13] = {};
            const bool tsn = ton && ts_dev_ < 16;
            auto & tbp = tb[ts_dev_ & 15][hx ? 2 : X.on ? 1 : 0][n];
            auto & tnp = tn[ts_dev_ & 15][hx ? 2 : X.on ? 1 : 0][n];
            if (tsn) {
                if (!tbp) { G9_CK(hipMalloc((void **) &tbp, 64 * 16 * 8)); G9_CK(hipMemsetAsync(tbp, 0, 64 * 16 * 8, st_)); }
                A.ts = tbp;
            }
            if (hx) switch (n) {
                case 4: k_hcx<4><<<64, 512, 0, st_>>>(A, X); break;
                case 5: k_hcx<5><<<64, 512, 0, st_>>>(A, X); break;
                case 6: k_hcx<6><<<64, 512, 0, st_>>>(A, X); break;
                case 7: k_hcx<7><<<64, 512, 0, st_>>>(A, X); break;
                case 8: k_hcx<8><<<64, 512, 0, st_>>>(A, X); break;
                case 9: k_hcx<9><<<64, 512, 0, st_>>>(A, X); break;
                case 10: k_hcx<10><<<64, 512, 0, st_>>>(A, X); break;
                case 11: k_hcx<11><<<64, 512, 0, st_>>>(A, X); break;
                default: k_hcx<12><<<64, 512, 0, st_>>>(A, X);
            } else switch (n) {
                case 1: k_hcw<1><<<60, 512, 0, st_>>>(A, X); break;
                case 2: k_hcw<2><<<60, 512, 0, st_>>>(A, X); break;
                case 3: k_hcw<3><<<60, 512, 0, st_>>>(A, X); break;
                default: k_hcw<4><<<60, 512, 0, st_>>>(A, X);
            }
            if (tsn && ++tnp % tev == 0) {
                unsigned long long hh[64 * 16];
                G9_CK(hipStreamSynchronize(st_));
                G9_CK(hipMemcpy(hh, tbp, sizeof hh, hipMemcpyDeviceToHost));
                G9_CK(hipMemsetAsync(tbp, 0, sizeof hh, st_));
                int khz = 0; G9_CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, ts_dev_));
                const double us = 1e3 / khz;
                static const char * nmw[16] = {"yl", "down", "arrive", "grid", "lo", "end", "swap", "", "u.norm", "u.yu", "u.dots", "", "", "", "", ""},
                                  * nmx[16] = {"yl", "down", "arrive", "grid2", "lo", "end", "swap", "", "u.norm", "u.grid1", "u.yu", "u.dots", "", "", "", ""};
                const char ** nm = hx ? nmx : nmw;
                std::string l;
                for (int k = 0; k < 15; ++k) {
                    if (!*nm[k]) continue;
                    double mx = 0, sm = 0, mn = 1e30; int nb = 0;
                    for (int bb = 0; bb < 64; ++bb) {
                        if (!hh[bb * 16 + 15] || !hh[bb * 16 + k]) continue;
                        const double v = hh[bb * 16 + k] * us / hh[bb * 16 + 15]; mx = std::max(mx, v); mn = std::min(mn, v); sm += v; ++nb;
                    }
                    char cb[96]; snprintf(cb, 96, " %s %.1f/%.1f/%.1f", nm[k], nb ? mn : 0, nb ? sm / nb : 0, mx); l += cb;
                }
                fprintf(stderr, "hcw-ts dev %d nt %d split %d, %llu calls (us since the block's start, min/mean/max over blocks):%s\n", ts_dev_, n, X.on, hh[15], l.c_str());
            }
        };
        static const bool hf = !getenv("G9_HC_F") || atoi(getenv("G9_HC_F")) != 0;   // one column: k_q4_hcf (one launch); G9_HC_F=0 off
        // Opt in on layer splits, keeping shared streams on the existing path.
        static const bool layer_hc = getenv("G9_LAYER_HC") && atoi(getenv("G9_LAYER_HC")) != 0;
        static const bool r6 = getenv("G9_R6_HC") && atoi(getenv("G9_R6_HC")) == 1;   // one card only (G9_R6_HC)
        const int cdev = comm_ ? ts_dev_ : (split_ && stage_ >= 0 ? stages_[stage_]->dev : coop_dev_);
        const bool r6_1_ok = r6 && split_ == 0 && !comm_ && !rs_ && !o_.reader && Wd.L.n_rg == (inject ? 5 : 4) &&
                             coop_max_resident(cdev, q4_r6_kern(1, inject), 256) >= 33;
        const bool hcw_1_ok = hcw >= 1 && inject && Wd.L.n_rg == 5 &&
                              coop_max_resident(cdev, (const void *) k_hcw<1>, 512) >= 60;
        const bool hcf_1_ok = coop_max_resident(cdev, (const void *) k_q4_hcf<3>, 256) >= (int) Wd.L.n_rg * 12;
        const CoopHcPlan hc_plan = nt > 1 ? q4_hc_plan(nt, rs_, comm_, cdev) : CoopHcPlan{};
        const bool r6_n_ok = nt > 1 && r6 && !comm_ && !rs_ && !o_.reader && nt <= 3 &&
                             coop_max_resident(cdev, q4_r6_kern(nt, true), 256) >= 33;
        if (hf && !card_shared && nt == 1 && m == 3 && (split_ == 0 || layer_hc) && (!comm_ || rs_) && Wd.L.n_rg * 12 >= Q4_E / 64 && Wd.L.n_rg * 12 <= 60 &&
            (r6_1_ok || hcw_1_ok || hcf_1_ok)) {
            if (r6_1_ok) {
                const bool fq8 = q4_fuse_q8_on();
                q4_r6_hc(nt, Wd.mat(0), Wd.L.rg_bytes, Wu.mat(0), Wu.L.rg_bytes, R, bo, io, inn, nw, hl, sc, c.eps, xo, fq8 ? qo : nullptr, st_);
                if (inject) hinj_p_ ^= 1;
                q8_src_ = fq8 ? xn_.as<float>() : nullptr;
                return;
            } else if (hcw_1_ok) {
                run_w(1, 0, HcCs{});
                hinj_p_ ^= 1;
                q8_src_ = xn_.as<float>();
                return;
            } else {
                // G9_HCF_TS (debug): per-block phase times, printed every 8000 calls a card
                static const bool hts_on = getenv("G9_HCF_TS") != nullptr;
                static unsigned long long * htb[16] = {};
                static long htn[16] = {};
                unsigned long long * hts = nullptr;
                if (hts_on && ts_dev_ < 16) {
                    if (!htb[ts_dev_]) { G9_CK(hipMalloc((void **) &htb[ts_dev_], 64 * 8 * 8)); G9_CK(hipMemsetAsync(htb[ts_dev_], 0, 64 * 8 * 8, st_)); }
                    hts = htb[ts_dev_];
                }
                k_q4_hcf<3><<<dim3((unsigned) Wd.L.n_rg * 12), 256, 0, st_>>>(Wd.mat(0), Wd.L.rg_bytes, Wu.mat(0), Wu.L.rg_bytes, (int) Wd.L.n_rg,
                    R, bo, io, inn, nw, hl, ps, NL, sc, c.eps, xo, qo, hts);
                if (hts && ++htn[ts_dev_] % 8000 == 0) {
                    unsigned long long h[64 * 8];
                    G9_CK(hipStreamSynchronize(st_));
                    G9_CK(hipMemcpy(h, hts, sizeof h, hipMemcpyDeviceToHost));
                    G9_CK(hipMemsetAsync(hts, 0, sizeof h, st_));
                    int khz = 0; G9_CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, ts_dev_));
                    const double us = 1e3 / khz;
                    static const char * nm[5] = {"norm", "down", "bar", "uprd", "up"};
                    std::string l;
                    const int G = (int) Wd.L.n_rg * 12;
                    for (int k = 0; k < 5; ++k) {
                        double mx = 0, sm = 0, mn = 1e30; int nb = 0;
                        for (int bb = 0; bb < G; ++bb) {
                            if (!h[bb * 8 + 7] || (k >= 3 && bb >= Q4_E / 64)) continue;
                            const double v = h[bb * 8 + k] * us / h[bb * 8 + 7]; mx = std::max(mx, v); mn = std::min(mn, v); sm += v; ++nb;
                        }
                        char cb[96]; snprintf(cb, 96, " %s %.1f/%.1f/%.1f", nm[k], nb ? mn : 0, nb ? sm / nb : 0, mx); l += cb;
                    }
                    fprintf(stderr, "hcf-ts dev %d, %llu calls (us: min/mean/max over blocks):%s\n", ts_dev_, h[7], l.c_str());
                }
            }
        } else if (const bool fnk = (hc_plan.ok || r6_n_ok) && nt <= q4_hc_fn() && inject && !card_shared && (split_ == 0 || layer_hc) && (!comm_ || rs_) && Wd.L.n_rg == 5;
                   q4_cols() && nt > 1 && m == 3 && q4_hc_b() && (nt <= 8 || (nt <= 16 && fnk) || (nt <= NMAX && fnk && hc_plan.use_x))) {
            // q4-slotsmax: the down half for all B columns at once (k_hc_norm_b + k_hc_down_b, qwen4_slots.inc), then k_q4_hcup
            // (2 .. 8 columns; 9 .. NMAX: k_hcfn only, else the C-column launches below)
            block_q8_1 * yqd = (block_q8_1 *) hgate_.p;   // [nt][hc][E / 32] q8_1 (hgate_ is the unfused path's; not used here)
            if (fnk) {
                if (r6_n_ok) {
                    const bool fq8 = q4_fuse_q8_on();
                    q4_r6_hc(nt, Wd.mat(0), Wd.L.rg_bytes, Wu.mat(0), Wu.L.rg_bytes, R, bo, io, inn, nw, hl, sc, c.eps, xo, fq8 ? qo : nullptr, st_);
                    hinj_p_ ^= 1;
                    q8_src_ = fq8 ? xn_.as<float>() : nullptr;
                    return;
                }
                // row split, from cs columns: each card mixes half of the columns (card 0 the first ceil(nt / 2)), applies the
                // other half's inject to its copy of R, and k_hcfn swaps xo and the new injects (HcCs). Same sums in the same
                // order, bit-identical. Two MI25s, UD-Q4_K_XL: G9_HC_CS=N switches it on from N columns (N >= 4), 0: off;
                // default 5 on gfx900 (4 loses to swap overhead; 5..16 win), off on other GPUs (untested).
                const int cs = q4_hc_cs();
                // k_hcfn: at most 8 columns a block (16 a pass), their injects behind them; k_hcx: at most 6 (12 a card), injects from 512
                static_assert(Qwen35::NMAX <= 24 && HC_FS == TS_FS && HC_OFF >= 64 * 1024 && (1 << 17) - HC_OFF >= 64 * HC_CAP
                              && 8 * 64 + 8 * Q4_HC <= HC_CAP, "the mixers' swap slots");
                HcCs X{};
                int nr = nt, c0 = 0;
                if (cs >= 4 && nt >= cs && rs_ && comm_) {
                    const int r = ts_rank_, n0 = (nt + 1) / 2;
                    TsComm & CM = *comm_;
                    c0 = r ? n0 : 0; nr = r ? nt - n0 : n0;
                    X.on = hc_own_ ? 2 : 1; X.p0 = r ? 0 : n0; X.np = nt - nr; X.seq = CM.sq<&Q4Step::seq2>(r, ++CM.seq2[r]);
                    X.R = R; X.bo = bo; X.inj = io; X.xo = xo; X.qo = qo; X.inj_new = inn;
                    X.mine = CM.rb[r][r]; X.other = CM.rb[r][r ^ 1]; X.fm = CM.rf[r][r]; X.fo = CM.rf[r][r ^ 1];
                    X.err = CM.derr[r] + 1; X.lim = CM.limit[r];
                }
                // both cards take the same kernel: k_hcx cuts the swap by blocks of half of a card's columns
                if (hc_plan.use_x) {
                    if (nt > 16 && X.on == 1 && bo) {   // no blocks left for the other card's combines
                        k_hc_post<<<dim3((E + 255) / 256, X.np), 256, 0, st_>>>(R + (size_t) X.p0 * HW, bo + (size_t) X.p0 * E, io + (size_t) X.p0 * Q4_HC, E, c.hc);
                        X.on = 2;
                    }
                    comm_->trace_pre(ts_rank_, st_, "k_hcx", comm_->seq2[ts_rank_], (size_t) nt);
                    run_w(nr, c0, X, true);
                    comm_->trace_post(ts_rank_, st_, "k_hcx", comm_->seq2[ts_rank_], (size_t) nt);
                    hinj_p_ ^= 1;
                    q8_src_ = xn_.as<float>();
                    return;
                }
                if (hc_plan.w[X.on ? ts_rank_ : 0]) {
                    if (X.on) comm_->trace_pre(ts_rank_, st_, "k_hcw", comm_->seq2[ts_rank_], (size_t) nt);
                    run_w(nr, c0, X);
                    if (X.on) comm_->trace_post(ts_rank_, st_, "k_hcw", comm_->seq2[ts_rank_], (size_t) nt);
                    hinj_p_ ^= 1;
                    q8_src_ = xn_.as<float>();
                    return;
                }
                if (X.on) comm_->trace_pre(ts_rank_, st_, "k_hcfn", comm_->seq2[ts_rank_], (size_t) nt);
                float * Rc = R + (size_t) c0 * Q4_HC * E;
                const float * boc = bo ? bo + (size_t) c0 * E : nullptr;
                float * ioc = io + (size_t) c0 * Q4_HC, * innc = inn + (size_t) c0 * Q4_HC, * xoc = xo + (size_t) c0 * E;
                block_q8_1 * qoc = qo + (size_t) c0 * (E / 32);
#define Q4_FN(N_) case N_: k_hcfn<N_><<<60, 256, 0, st_>>>(Wd.mat(0), Wd.L.rg_bytes, Wu.mat(0), Wu.L.rg_bytes, Rc, boc, ioc, innc, nw, yqd, hl, \
                    (int64_t) nr * NL, NL, sc, c.eps, (block_q8_1 *) q8b_.p, xoc, qoc, X); break;
                switch (nr) { Q4_FN(2) Q4_FN(3) Q4_FN(4) Q4_FN(5) Q4_FN(6) Q4_FN(7) Q4_FN(8) Q4_FN(9) Q4_FN(10) Q4_FN(11) Q4_FN(12)
                              Q4_FN(13) Q4_FN(14) Q4_FN(15) default: Q4_FN(16) }
#undef Q4_FN
                if (X.on) comm_->trace_post(ts_rank_, st_, "k_hcfn", comm_->seq2[ts_rank_], (size_t) nt);
                hinj_p_ ^= 1;
                q8_src_ = xn_.as<float>();
                return;
            }
            if (hc_own_) throw std::runtime_error("qwen4: G9_HC_OWN without the column split");
            k_hc_norm_b<<<dim3(Q4_HC, nt), 256, 0, st_>>>(R, bo, io, nw, yqd, sc, c.eps);
            const dim3 gdb((unsigned) Wd.L.n_rg, 12);
            if (nt <= 2) k_hc_down_b<3, 2><<<gdb, 256, 0, st_>>>(Wd.mat(0), Wd.L.rg_bytes, yqd, hl, ps, NL, nt);
            else if (nt <= 4) k_hc_down_b<3, 4><<<gdb, 256, 0, st_>>>(Wd.mat(0), Wd.L.rg_bytes, yqd, hl, ps, NL, nt);
            else k_hc_down_b<3, 8><<<gdb, 256, 0, st_>>>(Wd.mat(0), Wd.L.rg_bytes, yqd, hl, ps, NL, nt);
            // the up half stays k_q4_hcup (its C columns a block: grid (E / 64, nz) keeps the CUs busy; one block for all
            // columns was 40 us a mixer at B = 8 against 27)
            // G9_HC_UH = columns a block of k_hc_up_h (2 blocks a CU; default 2), 0: k_q4_hcup
            static const int uh = getenv("G9_HC_UH") ? atoi(getenv("G9_HC_UH")) : 2;
            if (uh > 0) {
                const int nc = uh >= 8 ? 8 : uh >= 4 ? 4 : 2;
                const dim3 gh(E / 64, (nt + nc - 1) / nc);
                if (nc == 8) k_hc_up_h<12, 8><<<gh, 256, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hl, ps, NL, R, bo, io, inn, nw, sc, xo, qo, nt);
                else if (nc == 4) k_hc_up_h<12, 4><<<gh, 256, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hl, ps, NL, R, bo, io, inn, nw, sc, xo, qo, nt);
                else k_hc_up_h<12, 2><<<gh, 256, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hl, ps, NL, R, bo, io, inn, nw, sc, xo, qo, nt);
            } else if (C >= 8) k_q4_hcup<12, 8><<<gu, 256, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hl, ps, NL, R, bo, io, inn, nw, sc, xo, qo, nt);
            else if (C >= 4) k_q4_hcup<12, 4><<<gu, 256, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hl, ps, NL, R, bo, io, inn, nw, sc, xo, qo, nt);
            else if (C >= 2) k_q4_hcup<12, 2><<<gu, 256, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hl, ps, NL, R, bo, io, inn, nw, sc, xo, qo, nt);
            else k_q4_hcup<12, 1><<<gu, 256, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hl, ps, NL, R, bo, io, inn, nw, sc, xo, qo, nt);
        } else if (hp == 2 && nt > 1) {
            const unsigned nz2 = (unsigned) ((nt + 1) / 2);
            const dim3 gd2((unsigned) Wd.L.n_rg, 4 * m, nz2), gu2(E / 64, nz2);
#define Q4_HCP(M_) case M_: k_q4_hcdown_p<M_, 2><<<gd2, 512, 0, st_>>>(Wd.mat(0), Wd.L.rg_bytes, R, bo, io, nw, hl, ps, NL, sc, c.eps, nt); \
                k_q4_hcup_p<4 * M_, 2><<<gu2, 512, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hl, ps, NL, R, bo, io, inn, nw, sc, xo, qo, nt); break;
            switch (m) { Q4_HCP(1) Q4_HCP(2) Q4_HCP(3) default: Q4_HCP(4) }
#undef Q4_HCP
        } else
        switch (m) {
        Q4_HC_M(1) Q4_HC_M(2) Q4_HC_M(3) default: Q4_HC_M(4)
        }
#undef Q4_HC_M
#undef Q4_HC_CASE
        if (inject) hinj_p_ ^= 1;
        q8_src_ = xn_.as<float>();
        return;
    }
    const bool pn = !slow && E % 256 == 0 && E <= 16 * 256;
    if (pn) k_hc_post_norm<256><<<dim3(c.hc, nt), 256, 0, st_>>>(R, bo, q4_inj(), Vv(p + "norm.weight"), hxn_.as<float>(),
                                                               nt <= mv_cols_ ? (block_q8_1 *) q8_.p : nullptr, E, c.eps);
    else {
        if (bo) k_hc_post<<<dim3((E + 255) / 256, nt), 256, 0, st_>>>(R, bo, q4_inj(), E, c.hc);
        k_hc_norm<256><<<dim3(c.hc, nt), 256, 0, st_>>>(R, Vv(p + "norm.weight"), hxn_.as<float>(), E, c.eps);
    }
    q8_src_ = nullptr;
    if (pn && nt <= mv_cols_ && Wd.quant() && Wu.quant() && RK % 64 == 0 && RK <= 1024 && Wd.L.K == HW && Wu.L.K == RK) {
        // decode / forward_n: q8_ is the norm's q8_1; down split-K; partial sum + silu -> q8b_; up
        const int ks = mv_splits(Wd);
        mvq8n(Wd, q8_.p, HW / QK8, hli_.as<float>(), NL, nt, ks, (int64_t) nt * NL);
        k_hc_lo2<<<nt, RK, 0, st_>>>(hli_.as<float>(), ks, (int64_t) nt * NL, NL, RK, c.hc, (block_q8_1 *) q8b_.p,
                                    inject ? q4_inj() : nullptr);
        mvq8n(Wu, q8b_.p, RK / QK8, hgate_.as<float>(), Wu.L.N, nt);
    } else {
        mv(dn, hxn_.as<float>(), HW, hli_.as<float>(), nt);
        k_hc_lo<<<nt, 256, 0, st_>>>(hli_.as<float>(), NL, RK, c.hc, hlo2_.as<float>(), inject ? q4_inj() : nullptr);
        mv(p + "up.weight", hlo2_.as<float>(), RK, hgate_.as<float>(), nt);
    }
    // the block input, fp32 and q8_1 (the next matvecs and layer_moe's shared expert reuse q8_)
    k_hc_mix<<<dim3((E + 255) / 256, nt), 256, 0, st_>>>(hxn_.as<float>(), hgate_.as<float>(), E, c.hc, xn_.as<float>(), (block_q8_1 *) q8_.p);
    q8_src_ = xn_.as<float>();
}

float * Qwen35::q4_stage(int which, int n) {
    if (!pin_) {
        pin_cap_ = std::max<int>({(int) NMAX, (int) BMAX, pm_});
        G9_CK(hipHostMalloc((void **) &pin_, (size_t) 2 * pin_cap_ * c_.n_embd * 4, hipHostMallocDefault));
        G9_CK(hipEventCreateWithFlags(&pin_ev_, hipEventDisableTiming));
        G9_CK(hipEventRecord(pin_ev_, st_));
    }
    if (n > pin_cap_) return nullptr;
    G9_CK(hipEventSynchronize(pin_ev_));
    return pin_ + (size_t) which * pin_cap_ * c_.n_embd;
}

void Qwen35::hc_post(int nt) {
    k_hc_post<<<dim3((c_.n_embd + 255) / 256, nt), 256, 0, st_>>>(hres_.as<float>(), t_.as<float>(), q4_inj(), c_.n_embd, c_.hc);
}

void Qwen35::q4_embed(const float * rows, int nt) {
    const int E = c_.n_embd;
    float * pin = q4_stage(0, nt);
    if (pin) {
        memcpy(pin, rows, (size_t) nt * E * 4);
        G9_CK(hipMemcpyAsync(xn_.p, pin, (size_t) nt * E * 4, hipMemcpyHostToDevice, st_));
        G9_CK(hipEventRecord(pin_ev_, st_));
    } else G9_CK(hipMemcpyAsync(xn_.p, rows, (size_t) nt * E * 4, hipMemcpyHostToDevice, st_));
    if (q4g_on()) {
        if (q4g_->batched) k_q4g_bcast_b<<<dim3((E + 255) / 256, nt), 256, 0, st_>>>(xn_.as<float>(), hres_.as<float>(), E, c_.hc, q4g_->m9, q4g_->v, q4g_->bv);
        else k_q4g_bcast<<<dim3((E + 255) / 256, nt), 256, 0, st_>>>(xn_.as<float>(), hres_.as<float>(), E, c_.hc, q4g_->m9, q4g_->v);
    }
    else k_hc_bcast<<<dim3((E + 255) / 256, nt), 256, 0, st_>>>(xn_.as<float>(), hres_.as<float>(), E, c_.hc);
    q8_src_ = nullptr;
}

// PLE rows (llm_graph_input_qwen4exp_ple::set_input): token i's window is (x_i, x_{i-1}, .., x_{i-ngram+1}); predecessors
// from the committed history ptok_ then the chunk itself; a missing one or an EOS (ple.eos_token_id) cuts the window
// and everything before it reads as EOS (the token's own EOS does not cut). Embedding rows (toks null or < 0) hash as
// the image token. n-gram g (2 .. ngram): mixed = x_i m_0 ^ x_{i-1} m_1 ^ .. (uint64, wrapping); head h of it reads row
// mixed % vocab[h] + offset[h]. The 16 rows of 128 (IQ4_NL, ggml's dequantiser) make the 2048-float input of ple_key /
// ple_value, heads in order.
// host time in ple_gather (printed at exit): the gather reads an mmap, so page faults show here
struct Q4HostTime {
    double ms = 0, mx = 0; long calls = 0, toks = 0;
    ~Q4HostTime() { if (calls) fprintf(stderr, "qwen4 ple gather: %ld calls %ld tokens %.3f ms (%.4f ms a token; max call %.3f ms)\n", calls, toks, ms, ms / toks, mx); }
};
static Q4HostTime q4_ht;
static std::atomic<int64_t> q4_table_us{0};
double Qwen35::table_ms() { return q4_table_us.load() * 1e-3; }

// the table rows of token i of ple_all_ (NP predecessors first): row of head h at rows[h], h < (ngram - 1) heads_per
static void q4_ple_rows(const QwenConfig & c, const int64_t * all, int i, int64_t * rows) {
    const int NP = c.ple_ngram - 1, per = c.ple_heads_per;
    const int64_t eos = c.ple_eos;
    int64_t ctx[8];
    ctx[0] = all[NP + i];
    bool cut = false;
    for (int s = 1; s <= NP; ++s) {
        const int64_t t = cut ? -1 : all[NP + i - s];
        cut = cut || t < 0 || t == eos;
        ctx[s] = cut ? eos : t;
    }
    for (int g = 2; g <= c.ple_ngram; ++g) {
        uint64_t mixed = (uint64_t) ctx[0] * c.ple_mult[0];
        for (int j = 1; j < g; ++j) mixed ^= (uint64_t) ctx[j] * c.ple_mult[j];
        for (int k = 0; k < per; ++k) {
            const int h = (g - 2) * per + k;
            rows[h] = (int64_t) (mixed % (uint64_t) c.ple_vocab[h]) + c.ple_off[h];
        }
    }
}

// G9_PLE_PF (default 1): q4_body asks the kernel to read the pages of the rows the gather will need (MADV_WILLNEED, no
// wait), so the reads run in parallel. Measured before: a run whose table pages had left the page cache spent 5.4 ms a token
// in the gather (tg128 85 -> 54 tok/s). Asked once layer 0 is launched: a call a row (16 a token) is 0.26 ms of host time at 16
// columns, which the GPU waited for when ple_prep made them.
static bool q4_ple_pf() {
    static const bool on = !getenv("G9_PLE_PF") || atoi(getenv("G9_PLE_PF")) != 0;
    return on;
}

// asks for the pages of the rows of tokens i0 .. i1 - 1 of all (NP predecessors first)
static void q4_ple_want(const QwenConfig & c, const TensorInfo & t, const uint8_t * base, const int64_t * all, int i0, int i1) {
    const size_t rb = ggml_row_size(t.type, c.ple_dim), pg = 4096;
    const int nh = (c.ple_ngram - 1) * c.ple_heads_per;
    int64_t rows[64];
    for (int i = i0; i < i1; ++i) {
        q4_ple_rows(c, all, i, rows);
        for (int h = 0; h < nh; ++h) {
            const uintptr_t a = (uintptr_t) (base + (size_t) rows[h] * rb), a0 = a & ~(uintptr_t) (pg - 1);
            madvise((void *) a0, (a + rb - a0 + pg - 1) & ~(uintptr_t) (pg - 1), MADV_WILLNEED);
        }
    }
}

static thread_local int g_q4_ple_due = 0;   // tokens of ple_all_ whose pages q4_body asks for

void Qwen35::ple_prep(const int32_t * toks, int n) {
    const QwenConfig & c = c_;
    const int NP = c.ple_ngram - 1;
    ple_all_.resize((size_t) NP + n);
    for (int j = 0; j < NP; ++j) ple_all_[j] = ptok_[j];
    for (int i = 0; i < n; ++i) ple_all_[NP + i] = toks && toks[i] >= 0 ? toks[i] : c.ple_img;
    ple_n_ = n;
    // a prefill chunk: ple_ahead's thread asks
    g_q4_ple_due = !pla_need_ && q4_ple_pf() && pemb_t_ && n <= 64 ? n : 0;
}

// G9_PLE_AHEAD (default 1): a prompt's table rows are asked for in one go by a host thread as its reading starts. Cold rows
// (measured, a QLC NVMe, 16 rows a token): 11 ms a token as page faults, 0.1 ms asked for ahead.
bool Qwen35::ple_ahead(const int32_t * toks, int n, PleAhead & ah) {
    static const bool on = q4_ple_pf() && (!getenv("G9_PLE_AHEAD") || atoi(getenv("G9_PLE_AHEAD")) != 0);
    if (!on || !pemb_t_ || c_.ple_layer < 0) return false;
    const int NP = c_.ple_ngram - 1;
    PleAhead * a = &ah;
    a->all.resize((size_t) NP + n);
    for (int j = 0; j < NP; ++j) a->all[j] = ptok_[j];
    for (int i = 0; i < n; ++i) a->all[NP + i] = toks[i] >= 0 ? toks[i] : c_.ple_img;
    const uint8_t * base = (pf_ ? *pf_ : f_).data(*pemb_t_);
    a->t = std::thread([this, a, n, base] {
        for (int i = 0; i < n && !a->stop; i += 32) {
            const int e = std::min(n, i + 32);
            q4_ple_want(c_, *pemb_t_, base, a->all.data(), i, e);
            a->at = e;
        }
    });
    return true;
}

void Qwen35::ple_gather() {
    const QwenConfig & c = c_;
    const int PD = c.ple_dim, E = c.n_embd, n = ple_n_, nh = (c.ple_ngram - 1) * c.ple_heads_per;
    const auto t0 = std::chrono::steady_clock::now();
    const GGUFFile & pf = pf_ ? *pf_ : f_;
    const uint8_t * base = pf.data(*pemb_t_);
    const size_t rb = ggml_row_size(pemb_t_->type, PD);
    const auto * tr = ggml_get_type_traits(pemb_t_->type);
    int64_t rows[64];
    const int NP = c.ple_ngram - 1;
    if (pla_need_) while (pla_->at < pla_need_) std::this_thread::sleep_for(std::chrono::microseconds(50));
    for (int i = 0; i < n; ++i) {   // decode_batch (ple_B_): column i's own window
        if (ple_B_) q4_ple_rows(c, ple_bat_.data() + (size_t) i * (NP + 1), 0, rows);
        else q4_ple_rows(c, ple_all_.data(), i, rows);
        for (int h = 0; h < nh; ++h) {
            float * dst = prow_.data() + (size_t) i * E + (size_t) h * PD;
            const uint8_t * src = base + (size_t) rows[h] * rb;
            if (pemb_t_->type == GGML_TYPE_F32) memcpy(dst, src, (size_t) PD * 4);
            else tr->to_float(src, dst, PD);
        }
    }
    // TODO(perf): random 72-byte reads from an 11.5 GB mmap; upstream prefetches the rows (llama_prefetch_rows)
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    q4_table_us += (int64_t) (ms * 1e3);
    q4_ht.ms += ms; q4_ht.mx = std::max(q4_ht.mx, ms); ++q4_ht.calls; q4_ht.toks += n;
    ple_n_ = 0; ple_B_ = 0;
    float * pin = q4_stage(1, n);   // the embedding upload of this token / chunk (queued first) has to be done
    if (pin) {
        memcpy(pin, prow_.data(), (size_t) n * E * 4);
        G9_CK(hipMemcpyAsync(pemb_.p, pin, (size_t) n * E * 4, hipMemcpyHostToDevice, st_));
        G9_CK(hipEventRecord(pin_ev_, st_));
    } else G9_CK(hipMemcpyAsync(pemb_.p, prow_.data(), (size_t) n * E * 4, hipMemcpyHostToDevice, st_));
}

void Qwen35::ple_in(int nt) {
    const int E = c_.n_embd;
    const std::string p = L(c_.ple_layer, "ple_");
    if (ple_n_ > 0) ple_gather();   // here, not in ple_prep: the GPU runs the layers before this meanwhile
    if (!ple_mv9(M(p + "key.weight"), M(p + "value.weight"), nt)) {
        mv(p + "key.weight", pemb_.as<float>(), E, pkey_.as<float>(), nt);     // BF16: mv_f32 (decode), GEMM (prefill)
        mv(p + "value.weight", pemb_.as<float>(), E, pval_.as<float>(), nt);
    }
}

struct PleBTab { const float * hist[8]; int pcp[8]; };
__global__ void k_ple_conv_b(PleBTab tab, const float * __restrict__ pn, const float * __restrict__ pg,
                             const float * __restrict__ w, float * __restrict__ R, int C, int KC, int D, bool bstep) {
    const int c = blockIdx.x * 256 + threadIdx.x, b = blockIdx.y;
    if (c >= C) return;
    const int HN = (KC - 1) * D;
    const int pcp = bstep ? dint_base(g_q4_bstep.pcp[b]) : tab.pcp[b];
    const float * hist = tab.hist[b] + (int64_t) pcp * HN * C;
    const int64_t o = (int64_t) b * C;
    float y = 0.0f;
    for (int k = 0; k < KC; ++k) {
        const int off = -(KC - 1 - k) * D;
        const float x = off >= 0 ? pn[o + c] : hist[(int64_t) (HN + off) * C + c];
        y += w[(int64_t) c * KC + k] * x;
    }
    R[o + c] += pg[o + c] + y / (1.0f + expf(-y));
}

// PLE depthwise causal conv over a DFS-preorder token tree: walks parent[] back (KC - 1 - k) * D steps from each node.
__global__ void k_ple_conv_tree(const float * __restrict__ pn, const float * __restrict__ pg, const float * __restrict__ hist,
                                const float * __restrict__ w, float * __restrict__ R, Q4TreeDev tr, int C, int KC, int D) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    const int HN = (KC - 1) * D;
    for (int t = 0; t < tr.n; ++t) {
        int8_t anc[16];
        int cur = t, d = 0;
        while (cur >= 0 && d < 16) { anc[d++] = (int8_t) cur; cur = (int) tr.parent[cur]; }
        float y = 0.0f;
        for (int k = 0; k < KC; ++k) {
            const int back = (KC - 1 - k) * D;
            const float x = back < d ? pn[(int64_t) anc[back] * C + c] : hist[(int64_t) (HN - (back - d + 1)) * C + c];
            y += w[(int64_t) c * KC + k] * x;
        }
        R[(int64_t) t * C + c] += pg[(int64_t) t * C + c] + y / (1.0f + expf(-y));
    }
}

// PLE conv history commit along winning tree path path.idx[0..path.n-1].
__global__ void k_ple_hist_tree(const float * __restrict__ hist, const float * __restrict__ pn, Q4PathDev path, int C, int HN, float * __restrict__ ho) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    const int a = path.n;
    for (int j = 0; j < HN; ++j) {
        const int src = a + j;
        ho[(int64_t) j * C + c] = src < HN ? hist[(int64_t) src * C + c] : pn[(int64_t) path.idx[src - HN] * C + c];
    }
}

void Qwen35::ple_apply(int nt, const int * slots) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, HW = c.hcw(), HN = (c.ple_conv - 1) * c.ple_ngram;
    const std::string p = L(c.ple_layer, "ple_");
    if (!q4g_on()) ple_in(nt);   // a decode graph's pass: q4_body / q4_decode_batch did, before the graph
    k_ple_gate<256><<<dim3(c.hc, nt), 256, 0, st_>>>(pkey_.as<float>(), pval_.as<float>(), hres_.as<float>(), Vv(p + "norm_key.weight"),
        Vv(p + "norm_query.weight"), Vv(p + "norm_conv.weight"), pg_.as<float>(), pn_.as<float>(), E, c.eps);
    if (slots) {   // decode_batch / verify_batch: each slot's conv over its own history
        if (vseg_n_ > 0) {
            const int keep = slot_;
            for (int g = 0; g < vseg_n_; ++g) {
                use_slot(vseg_slot_[g]);
                const size_t o = (size_t) vseg_col_[g] * HW;
                k_ple_conv<<<(HW + 255) / 256, 256, 0, st_>>>(pn_.as<float>() + o, pg_.as<float>() + o, pconv_.as<float>() + (size_t) pcp_ * HN * HW,
                    Vv(p + "conv1d.weight"), hres_.as<float>() + o, vseg_len_[g], HW, c.ple_conv, c.ple_ngram);
            }
            use_slot(keep);
            return;
        }
        if (vc_ == 1 && nt <= BMAX) {
            PleBTab pt{};
            const bool dg = q4g_on();
            for (int b = 0; b < nt; ++b) {
                pt.hist[b] = st_pconv(slots[b]).as<float>();
                pt.pcp[b] = dg ? 0 : st_pcp(slots[b]);
            }
            k_ple_conv_b<<<dim3((HW + 255) / 256, nt), 256, 0, st_>>>(pt, pn_.as<float>(), pg_.as<float>(), Vv(p + "conv1d.weight"),
                hres_.as<float>(), HW, c.ple_conv, c.ple_ngram, dg);
            return;
        }
        const int keep = slot_;
        for (int b = 0; b < nt; b += vc_) {
            use_slot(slots[b]);
            const size_t o = (size_t) b * HW;
            k_ple_conv<<<(HW + 255) / 256, 256, 0, st_>>>(pn_.as<float>() + o, pg_.as<float>() + o, pconv_.as<float>() + (size_t) pcp_ * HN * HW,
                Vv(p + "conv1d.weight"), hres_.as<float>() + o, vc_, HW, c.ple_conv, c.ple_ngram);
        }
        use_slot(keep);
        return;
    }
    if (tree_active_) {
        k_ple_conv_tree<<<(HW + 255) / 256, 256, 0, st_>>>(pn_.as<float>(), pg_.as<float>(), pconv_.as<float>() + (size_t) pcp_ * HN * HW,
            Vv(p + "conv1d.weight"), hres_.as<float>(), tree_active_->to_dev(), HW, c.ple_conv, c.ple_ngram);
        return;
    }
    k_ple_conv<<<(HW + 255) / 256, 256, 0, st_>>>(pn_.as<float>(), pg_.as<float>(), pconv_.as<float>() + (q4g_on() ? 0 : (size_t) pcp_ * HN * HW),
        Vv(p + "conv1d.weight"), hres_.as<float>(), nt, HW, c.ple_conv, c.ple_ngram, q4g_v<&Q4Step::pcp>());
}

void Qwen35::ple_prep_tree(const Q4TreeSpec & tree) {
    const QwenConfig & c = c_;
    const int NP = c.ple_ngram - 1, nt = tree.n;
    ple_bat_.resize((size_t) nt * (NP + 1));
    int anc[Q4TreeSpec::MAX_NODES];
    for (int b = 0; b < nt; ++b) {
        int64_t * w = ple_bat_.data() + (size_t) b * (NP + 1);
        const int d = tree.depth[b];
        int cur = b;
        for (int s = 0; s <= d; ++s) { anc[s] = cur; cur = tree.parent[cur]; }
        for (int s = 1; s <= NP; ++s) {
            if (s <= d) {
                const int32_t tk = tree.tokens[anc[s]];
                w[NP - s] = tk >= 0 ? tk : c.ple_img;
            } else {
                w[NP - s] = ptok_[NP - (s - d)];
            }
        }
        w[NP] = tree.tokens[b] >= 0 ? tree.tokens[b] : c.ple_img;
    }
    ple_B_ = nt;
    ple_n_ = nt;
    g_q4_ple_due = 0;
    if (q4_ple_pf() && pemb_t_) {
        const GGUFFile & pf = pf_ ? *pf_ : f_;
        const uint8_t * base = pf.data(*pemb_t_);
        const size_t rb = ggml_row_size(pemb_t_->type, c.ple_dim), pg = 4096;
        const int nh = NP * c.ple_heads_per;
        int64_t rows[64];
        for (int b = 0; b < nt; ++b) {
            q4_ple_rows(c, ple_bat_.data() + (size_t) b * (NP + 1), 0, rows);
            for (int h = 0; h < nh; ++h) {
                const uintptr_t a = (uintptr_t) (base + (size_t) rows[h] * rb), a0 = a & ~(uintptr_t) (pg - 1);
                madvise((void *) a0, (a + rb - a0 + pg - 1) & ~(uintptr_t) (pg - 1), MADV_WILLNEED);
            }
        }
    }
}

void Qwen35::ple_commit_tree(const Q4TreeSpec & tree, const int * accepted_nodes, int n_acc) {
    const QwenConfig & c = c_;
    const int HW = c.hcw(), HN = (c.ple_conv - 1) * c.ple_ngram;
    float * h = pconv_.as<float>();
    const bool home = split_ && !far_;
    go_far();
    k_ple_hist_tree<<<(HW + 255) / 256, 256, 0, st_>>>(h + (size_t) pcp_ * HN * HW, pn_.as<float>(),
        Q4TreeSpec::path_to_dev(accepted_nodes, n_acc), HW, HN, h + (size_t) (pcp_ ^ 1) * HN * HW);
    if (home) go_home();
    pcp_ ^= 1;
    for (int i = 0; i < n_acc; ++i) {
        const int32_t tk = tree.tokens[accepted_nodes[i]];
        ptok_.erase(ptok_.begin());
        ptok_.push_back(tk >= 0 ? tk : c.ple_img);
    }
}

// after a committed tokens (decode 1, a prefill chunk, commit(a) of a forward_n): the conv history takes the last rows of
// pn_ (still the forward_n's: nothing between forward_n and commit runs the PLE layer), the host history the tokens
void Qwen35::ple_commit(const int32_t * toks, int a, int col) {
    const QwenConfig & c = c_;
    const int HW = c.hcw(), HN = (c.ple_conv - 1) * c.ple_ngram;
    float * h = pconv_.as<float>();
    const bool home = split_ && !far_;   // the PLE layer's buffers are on the far card
    go_far();
    k_ple_hist<<<(HW + 255) / 256, 256, 0, st_>>>(h + (size_t) pcp_ * HN * HW, pn_.as<float>() + (size_t) col * HW, a, HW, HN, h + (size_t) (pcp_ ^ 1) * HN * HW);
    if (home) go_home();
    pcp_ ^= 1;
    for (int i = 0; i < a; ++i) {
        ptok_.erase(ptok_.begin());
        ptok_.push_back(toks && toks[i] >= 0 ? toks[i] : c.ple_img);
    }
}

// indexer cache of attention layer il (phase 2 groundwork, G9_QSA_IDX=1): raw keys of the nt tokens at rows pbase ..,
// then the pooled key of every block whose last row is among them (j from pbase / P to (pbase + nt) / P - 1)
void Qwen35::qsa_index(int il, int nt, int pbase, bool defer) {
    const QwenConfig & c = c_;
    const int DI = c.idx_dim, P = c.idx_pool;
    if (!(m9_att_ & 1)) mv(L(il, "indexer.k_proj.weight"), xn_.as<float>(), c.n_embd, kidx_.as<float>(), nt);   // BF16: mv_f32, q8_ untouched
    if (defer) return;   // k_q4_r8_prep consumes kidx_ after the independent Q/K/V projections
    k_idx_raw<<<nt, DI, 0, st_>>>(kidx_.as<float>(), ik_[il].as<__half>(), q4g_v<&Q4Step::past>(0, pbase), DI, qsa_W_);
    const int j0 = pbase / P, j1 = (pbase + nt) / P;
    if (j1 > j0) {   // a decode graph's pass: the same test is in its key
        RopeP rp{powf(c.rope_base, -2.0f / c.rope_dims), c.rope_dims, {c.rope_sections[0], c.rope_sections[1], c.rope_sections[2], c.rope_sections[3]}};
        if (qsa_ip_q8_) {
            if (q4g_on())   // the most blocks that can end among nt rows
                k_qsa_pool_ip_q8<<<(nt + P - 1) / P, 128, 0, st_>>>(ik_[il].as<__half>(), Vv(L(il, "indexer.k_norm.weight")), (uint8_t *) ip_[il].p, 0, P, DI,
                                                                     c.eps, rp, q4g_v<&Q4Step::poff>(), qsa_W_, nullptr, q4g_v<&Q4Step::past>(), nt);
            else k_qsa_pool_ip_q8<<<j1 - j0, 128, 0, st_>>>(ik_[il].as<__half>(), Vv(L(il, "indexer.k_norm.weight")), (uint8_t *) ip_[il].p, j0, P, DI,
                                                             c.eps, rp, pos_off_, qsa_W_, q4_pool_pos_.as<int>());
        } else if (q4g_on())   // the most blocks that can end among nt rows
            k_idx_pool<<<(nt + P - 1) / P, 128, 0, st_>>>(ik_[il].as<__half>(), Vv(L(il, "indexer.k_norm.weight")), ip_[il].as<__half>(), 0, P, DI,
                                                          c.eps, rp, q4g_v<&Q4Step::poff>(), qsa_W_, nullptr, q4g_v<&Q4Step::past>(), nt);
        else k_idx_pool<<<j1 - j0, 128, 0, st_>>>(ik_[il].as<__half>(), Vv(L(il, "indexer.k_norm.weight")), ip_[il].as<__half>(), j0, P, DI,
                                             c.eps, rp, pos_off_, qsa_W_, q4_pool_pos_.as<int>());
    }
    // the selection itself: q4_attn (qwen4_qsa.inc)
}

#include "qwen4_hcpf.inc"

void Qwen35::q4_body(int nt, const int pos4[4], int pbase, int mode, bool lm) {
    const QwenConfig & c = c_;
    const int HW = c.hcw();
    const int lim = c.idx_pool > 0 ? c.idx_topk + c.idx_pool - 1 : o_.n_ctx;   // dense == upstream's selection up to here
    if (pbase + nt > lim && !qsa_dense_ && !qsa_on_)
        throw std::runtime_error("qwen4: past " + std::to_string(lim) + " tokens QSA selects blocks (phase 2, not drafted; G9_QSA_DENSE=1 runs dense)");
    q4_record_pool_positions(pbase, nt);
    if (mode == 2 && hcp_on(nt)) { q4_body_pf(nt, pos4, pbase); return; }
    // each block's combine (R += out 2 sigmoid(inject)) runs inside the next mixer's norm (hc_pre bo); PLE needs it first
    const float * pend = nullptr;
    // G9_HC_OWN (default on; 0: off): where the mixers' columns are cut between the cards, from the PLE layer on a card keeps only its own
    // columns of R and of the blocks' outputs. So each exchange of a partial output carries the other card's columns one way and its own the
    // other (half of the bytes: TsComm::sum_own, k_ffm), and R's halves cross once before the final mixer. The same sums, bit for bit.
    static const bool own_on = !getenv("G9_HC_OWN") || atoi(getenv("G9_HC_OWN")) != 0;
    const int cdev_body = comm_ ? ts_dev_ : (split_ && stage_ >= 0 ? stages_[stage_]->dev : coop_dev_);
    const CoopHcPlan hp_body = nt > 1 ? q4_hc_plan(nt, rs_, comm_, cdev_body) : CoopHcPlan{};
    const bool own = own_on && mode == 1 && rs_ && comm_ && comm_->lbuf[0] && !dfl_ && !split_ && !card_shared && q4_hc_cs() >= 4 && nt >= q4_hc_cs() &&
                     nt <= std::min(q4_hc_fn(), hp_body.use_x ? (int) NMAX : 16) && hp_body.ok && q4_cols() && q4_hc_b() && q4_hc_fuse() && q4_hc_dm() == 3 && !getenv("G9_HC_SLOW") &&
                     !M(L(0, "hc_attn_down_inject.weight")).L.row && rs_ko(c) && c.ple_layer >= 0;
    struct Own { bool & f; ~Own() { f = false; } } own_end{hc_own_};
    part(-nt);
    auto want = [&] {
        const auto t0 = std::chrono::steady_clock::now();
        q4_ple_want(c, *pemb_t_, (pf_ ? *pf_ : f_).data(*pemb_t_), ple_all_.data(), 0, g_q4_ple_due);
        q4_table_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
        g_q4_ple_due = 0;
    };
    // layers [l0, l1) of the pass, and what follows the last one. A decode graph's pass (q4g_on) is cut at ple_layer, the graph starts there
    auto run = [&](int l0, int l1) {
    for (int il = l0; il < l1; ++il) {
        if (il && mode == 2) pf_yield(true);
        if (g_q4_ple_due && (il == 1 || il == c.ple_layer)) want();
        if (il == c.ple_layer) { if (pend) hc_post(nt); pend = nullptr; ple_apply(nt); }
        if (own && il >= c.ple_layer) hc_own_ = true;   // no combine is pending at ple_layer: R is whole there
        if (split_ && il == split_) {   // the combine first (as for PLE), then the hc residual crosses
            if (pend) hc_post(nt);
            pend = nullptr;
            hop(hres_, (size_t) nt * HW * 4);
            if (mode == 2 && gemm_) gemm_->begin();
        }
        part(POTHER);
        // GDN: the merged qkv + z matvec is an mv9 from 5 columns on; attention: attn_mv9 at any width
        g_q4_yf = q4_yf_on() && mode != 2 && nt <= NMAX && (c.is_recr[il] ? nt >= 5 : idx_on_);
        hc_pre(L(il, "hc_attn_"), hres_.as<float>(), nt, true, pend);
        g_q4_yf = false;
        dfl_tap(il, nt);
        part(PMIX);
        if (c.is_recr[il]) {
            if (mode == 0) layer_gdn(il); else if (mode == 1) { if (tree_active_) layer_gdn_tree(il, *tree_active_); else layer_gdn_n(il, nt); } else layer_gdn_pf(il, nt);
        } else {
            attn_mv9(il, nt, pbase);
            layer_attn(il, pos4, nt, pbase);
            m9_att_ = 0;
        }
        part(c.is_recr[il] ? PGDN : PATT);
        ts_sum(t_.as<float>(), (size_t) nt * c.n_embd);
        hc_pre(L(il, "hc_ffn_"), hres_.as<float>(), nt, true, t_.as<float>());
        part(PMIX);
        if (il == c.n_layer - 1 && hc_own_) hc_own_ = false;   // the final mixer combines every column: the last output whole
        layer_moe(il, nt);
        part(PFFN);
        ts_sum(t_.as<float>(), (size_t) nt * c.n_embd);
        pend = t_.as<float>();
    }
    if (l1 < c.n_layer) { if (pend) hc_post(nt); pend = nullptr; return; }   // the PLE layer needs the combine first
    if (own) {   // R's columns of the other card
        const int n0 = (nt + 1) / 2, r = ts_rank_;
        const size_t a = (size_t) n0 * HW, b = (size_t) (nt - n0) * HW;
        float * R = hres_.as<float>();
        comm_->xch(r, R + (r ? a : 0), r ? b : a, R + (r ? 0 : a), r ? a : b, st_, false, false);
        part(PJOIN);
    }
    hc_pre("output_hc_", hres_.as<float>(), nt, false, pend);   // the final mixer is the output norm -> xn_ (R combined in place)
    // the MTP h (the final residual)
    if (q4g_on()) k_q4g_copy<<<std::min(240, nt * HW / 1024), 256, 0, st_>>>(hres_.as<float4>(), hbuf_.as<float4>(), nt * HW / 4);
    else G9_CK(hipMemcpyAsync(hbuf_.p, hres_.p, (size_t) nt * HW * 4, hipMemcpyDeviceToDevice, st_));
    part(PMIX, true);
    if (!lm) return;
    if (prof_lm && mode == 1) G9_CK(hipEventRecord(prof_lm, st_));
    mv(q4_lm(f_), xn_.as<float>(), c.n_embd, logits_.as<float>(), nt);
    };
    const int cut = c.ple_layer;
    if (!q4g_on() || cut < 0) { q4g_run([&] { run(0, c.n_layer); }); return; }
    run(0, cut);
    pend = nullptr;
    if (g_q4_ple_due) want();
    ple_in(nt);
    q4g_run([&] { pend = nullptr; run(cut, c.n_layer); });
}

// G9_HC_CV (default 1): hc mixer columns a block in the MTP verify (forward_n) and a multi-pair draft step: the weights
// are read once for C columns (k_q4_hcdown / k_q4_hcup C > 1, decode_batch's; each column's sums are the C = 1 kernel's)
static int q4_hc_cv() { static const int v = getenv("G9_HC_CV") ? std::max(1, atoi(getenv("G9_HC_CV"))) : 1; return v; }
struct HcCols { int & m; int v; HcCols(int & m_, int nv) : m(m_), v(m_) { m = nv; } ~HcCols() { m = v; } };

const float * Qwen35::q4_decode(int token, const float * embd, const int * pos4in) {
    const QwenConfig & c = c_;
    if (n_past_ + 1 > o_.n_ctx) throw std::runtime_error("qwen4: context full");
    if (token >= 0) { embed_row(f_, *emb_, token, hrow_.data()); embd = hrow_.data(); }
    go_far();
    struct End { Qwen35 & m; ~End() { m.q4g_end(); } } end{*this};
    if (!pos4in) (void) q4g_begin(0, 1, n_past_);
    q4_embed(embd, 1);
    int pos4[4] = {n_past_ + pos_off_, n_past_ + pos_off_, n_past_ + pos_off_, n_past_ + pos_off_};
    if (pos4in) for (int i = 0; i < 4; ++i) pos4[i] = pos4in[i];
    const int32_t tk = token;
    if (c.ple_layer >= 0) ple_prep(&tk, 1);
    q4_body(1, pos4, n_past_, 0, true);
    q4g_end();
    if (c.ple_layer >= 0) ple_commit(&tk, 1);
    dfl_feed(0, 1, n_past_);
    ++n_past_;
    kvh_flush();
    return logits_.as<float>();
}

// Hidden extraction based on @tolylee's Clef-2 prototype (discussion #46).
void Qwen35::clef_append(int n) {
    if (n > clef_left_) throw std::runtime_error("Clef hidden row overflow");
    const size_t cells = (size_t)n * c_.n_embd;
    G9_CK(hipMemcpyAsync(clef_dst_, xn_.p, cells * sizeof(float), hipMemcpyDeviceToDevice, st_));
    clef_left_ -= n;
    clef_dst_ += cells;
}

void Qwen35::clef_rows(const clef::Record & record, float * device_rows) {
    const int n = (int)record.ids.size();
    const int32_t * ids = record.ids.data();
    if (f_.arch() != "clef2" || split_ || comm_ || n < 1 || n > o_.n_ctx || !device_rows || clef_dst_)
        throw std::runtime_error("Clef requires one card and one complete record");
    reset();
    clef_dst_ = device_rows;
    clef_left_ = n;
    try {
        int offset = 0;
        for (const auto & im : record.images) {
            const int64_t count = (int64_t)im.nx * im.ny;
            if (im.at < offset || im.nx < 1 || im.ny < 1 || count > n - im.at ||
                im.rows.size() != size_t(count) * c_.n_embd)
                throw std::runtime_error("invalid Clef vision span");
            if (offset < im.at) q4_prefill(ids + offset, im.at-offset, false, nullptr);
            q4_prefill_image(im.rows.data(), im.nx, im.ny, false);
            offset = im.at + int(count);
        }
        if (offset < n) q4_prefill(ids + offset, n-offset, false, nullptr);
        G9_CK(hipStreamSynchronize(st_));
        if (clef_left_) throw std::runtime_error("incomplete Clef hidden rows");
    } catch (...) {
        clef_dst_ = nullptr;
        (void) hipStreamSynchronize(st_);
        throw;
    }
    clef_dst_ = nullptr;
}

void Qwen35::q4_forward_n(const int32_t * toks, int n) {
    const QwenConfig & c = c_;
    const int E = c.n_embd;
    if (n < 1 || n > NMAX) throw std::runtime_error("qwen4: forward_n 1..NMAX tokens");
    if (n_past_ + n > o_.n_ctx) throw std::runtime_error("qwen4: context full");
    for (int i = 0; i < n; ++i) embed_row(f_, *emb_, toks[i], hrow_.data() + (size_t) i * E);
    go_far();
    struct End { Qwen35 & m; ~End() { m.q4g_end(); } } end{*this};
    (void) q4g_begin(1, n, n_past_);
    q4_embed(hrow_.data(), n);
    fwd_toks_.assign(toks, toks + n);
    if (c.ple_layer >= 0) ple_prep(toks, n);
    const int pp0 = n_past_ + pos_off_;
    int pos4[4] = {pp0, pp0, pp0, pp0};
    {
        HcCols hc(hcc_, q4_hc_cv());
        q4_body(n, pos4, n_past_, 1, !clef_dst_);
    }
    if (clef_dst_) clef_append(n);
    last_n_ = n;
    last_tree_valid_ = false;
}

void Qwen35::q4_verify_tree(const Q4TreeSpec & tree) {
    const QwenConfig & c = c_;
    const int E = c.n_embd;
    if (!tree.valid()) throw std::runtime_error("qwen4: verify_tree invalid Q4TreeSpec");
    const int nt = tree.n;
    if (n_past_ + nt > o_.n_ctx) throw std::runtime_error("qwen4: context full");
    for (int i = 0; i < nt; ++i) embed_row(f_, *emb_, tree.tokens[i], hrow_.data() + (size_t) i * E);
    go_far();
    q4_embed(hrow_.data(), nt);
    if (c.ple_layer >= 0) ple_prep_tree(tree);
    const int pp0 = n_past_ + pos_off_;
    int pos4[4] = {pp0, pp0, pp0, pp0};
    struct TreeGuard { const Q4TreeSpec *& p; ~TreeGuard() { p = nullptr; } } tg{tree_active_};
    tree_active_ = &tree;
    {
        HcCols hc(hcc_, q4_hc_cv());
        q4_body(nt, pos4, n_past_, 1, !clef_dst_);
    }
    if (clef_dst_) clef_append(nt);
    last_tree_ = tree;
    last_tree_valid_ = true;
    last_n_ = nt;
}

const float * Qwen35::q4_prefill(const int32_t * toks, int n, bool mtp_pairs, float * all_logits) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, V = c.n_vocab, HW = c.hcw();
    if (n < 1) throw std::runtime_error("qwen4: prefill of no tokens");
    if (n_past_ + n > o_.n_ctx) throw std::runtime_error("qwen4: context full");
    auto pairs = [&](const float * hrows, int k, const int32_t * tk, int p0) {   // MTP pairs (h_{j-1}, x_j), h rows HW wide
        G9_CK(hipMemcpyAsync(hcat_.p, hpend_.p, (size_t) HW * 4, hipMemcpyDeviceToDevice, st_));
        if (k > 1) G9_CK(hipMemcpyAsync(hcat_.as<float>() + HW, hrows, (size_t) (k - 1) * HW * 4, hipMemcpyDeviceToDevice, st_));
        G9_CK(hipMemcpyAsync(hpend_.p, hrows + (size_t) (k - 1) * HW, (size_t) HW * 4, hipMemcpyDeviceToDevice, st_));
        q4_mtp(hcat_.as<float>(), tk, k, p0, false, nullptr);
    };
    if (pm_ <= 0 || (!all_logits && n < pf_min_)) {   // forward_n chunks (decode's arithmetic)
        for (int s = 0; s < n;) {
            const int k = std::min(NMAX, n - s), p0 = n_past_;
            q4_forward_n(toks + s, k);
            if (all_logits) {
                if (rs_) for (int i = 0; i < k; ++i) rs_row(false, (int64_t) i * V, all_logits + (size_t) (s + i) * V);
                else if (!ts_rank_) G9_CK(hipMemcpyAsync(all_logits + (size_t) s * V, logits_.p, (size_t) k * V * 4, hipMemcpyDeviceToHost, st_));
                G9_CK(hipStreamSynchronize(st_));
            }
            commit(k);
            if (!clef_dst_ && s + k == n && k > 1) G9_CK(hipMemcpyAsync(logits_.p, logits_n(k - 1), (size_t) V * 4, hipMemcpyDeviceToDevice, st_));
            if (mtp_on_ && mtp_pairs) pairs(h_n(0), k, toks + s, p0);
            s += k;
        }
        last_n_ = 0;
        return logits_.as<float>();
    }
    int P = 0;
    const int nch = (n + pm_ - 1) / pm_;
    PleAhead ahead;
    const bool ask = ple_ahead(toks, n, ahead);
    struct Need { int & v; ~Need() { v = 0; } } need{pla_need_};
    for (int s = 0, ci = 0; s < n; s += P, ++ci) {
        pla_need_ = 0;   // pf_yield may run a decode round or read another prompt on this object
        if (ci) pf_yield(false);
        P = (n - s + nch - ci - 1) / (nch - ci);
        go_far();
        gemm_->begin();
        for (int i = 0; i < P; ++i) embed_row(f_, *emb_, toks[s + i], hrow_.data() + (size_t) i * E);
        q4_embed(hrow_.data(), P);
        if (ask) { pla_ = &ahead; pla_need_ = s + P; }
        if (c.ple_layer >= 0) ple_prep(toks + s, P);
        const int pp0 = n_past_ + pos_off_;
        int pos4[4] = {pp0, pp0, pp0, pp0};
        q4_body(P, pos4, n_past_, 2);
        if (clef_dst_) clef_append(P);
        if (c.ple_layer >= 0) ple_commit(toks + s, P);
        if (all_logits)
            for (int r = 0; r < P; r += NMAX) {
                const int k = std::min(NMAX, P - r);
                mv(q4_lm(f_), xn_.as<float>() + (size_t) r * E, E, logits_.as<float>(), k);
                if (rs_) for (int i = 0; i < k; ++i) rs_row(false, (int64_t) i * V, all_logits + (size_t) (s + r + i) * V);
                else if (!ts_rank_) G9_CK(hipMemcpyAsync(all_logits + (size_t) (s + r) * V, logits_.p, (size_t) k * V * 4, hipMemcpyDeviceToHost, st_));
                G9_CK(hipStreamSynchronize(st_));
            }
        if (!clef_dst_ && s + P == n) mv(q4_lm(f_), xn_.as<float>() + (size_t) (P - 1) * E, E, logits_.as<float>(), 1);   // before the MTP pass reuses xn_
        if (mtp_on_ && mtp_pairs) pairs(hbuf_.as<float>(), P, toks + s, n_past_);
        if (n - s - P < 2048) dfl_feed(0, P, n_past_);   // a chunk whose rows all leave the drafter's window: skipped
        n_past_ += P;
        if (chunk_done) chunk_done();
        kvh_flush();
    }
    last_n_ = 0;
    if (gemm_) gemm_->end_prefill();
    return logits_.as<float>();
}

// graph_mtp: per stream s, res_s = eh_proj . [rms(e) enorm ; rms(h_s) hnorm_s] (one column a (token, stream)), then the
// QSA + MoE layer with its mixers; its residual (hc E) is the next draft step's h (mtp_h()); logits: the nextn.hc_head
// mixer on the last pair, then the trunk lm head.
const float * Qwen35::q4_mtp(const float * h, const int32_t * toks, int n, int pos0, bool want_logits, const float * embd) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, HW = c.hcw(), il = c.n_layer;
    if (!mtp_on_) throw std::runtime_error("qwen4: no MTP head loaded");
    if (n < 1 || n > std::max(NMAX, pm_)) throw std::runtime_error("qwen4: mtp 1..NMAX (prefill: chunk) pairs");
    const int lim = c.idx_pool > 0 ? c.idx_topk + c.idx_pool - 1 : o_.n_ctx;
    if (pos0 + n > lim && !qsa_dense_ && !qsa_on_) throw std::runtime_error("qwen4: MTP past the dense-exact range (QSA phase 2)");
    if (!embd) { for (int i = 0; i < n; ++i) embed_row(f_, *emb_, toks[i], hrow_.data() + (size_t) i * E); embd = hrow_.data(); }
    const std::string nx = "blk." + std::to_string(il) + ".nextn.";
    h = rs_mtp_hin(h, (size_t) n * HW);   // qwen4_rsmtph.inc: ts_h, or this rank's own copy (G9_RS_MTP_H)
    // mtpe_ and cat_ are sized for max(NMAX, BMAX) = 24 tokens (-70.3 MiB/card at NB=1024); chunk prefill MTP pairs.
    // Decode pairs (n <= NMAX) run in a single iteration using matvecs of mv_cols_ columns; prefill chunks use GEMM.
    const int mtp_cap = std::max<int>(NMAX, BMAX);
    const int ehc = n <= NMAX ? mv_cols_ : mnb_;
    for (int t0 = 0; t0 < n; t0 += mtp_cap) {
        const int m = std::min(mtp_cap, n - t0);
        mtp_upload(embd + (size_t) t0 * E, m);
        k_mtp_cat<256><<<dim3(c.hc, m), 256, 0, st_>>>(mtpe_.as<float>(), Vv(nx + "enorm.weight"),
            h + (size_t) t0 * HW, Vv(nx + "hnorm.weight"), cat_.as<float>(), E, c.eps);
        const int mc = m * c.hc;
        for (int r = 0; r < mc; r += ehc)
            mv(nx + "eh_proj.weight", cat_.as<float>() + (size_t) r * 2 * E, 2 * E,
               hres_.as<float>() + (size_t) (t0 * c.hc + r) * E, std::min(ehc, mc - r));
    }
    int pos4[4] = {pos0 + pos_off_, pos0 + pos_off_, pos0 + pos_off_, pos0 + pos_off_};
    HcCols hcv(hcc_, q4_hc_cv());
    hc_pre(L(il, "hc_attn_"), hres_.as<float>(), n, true);
    q4_record_pool_positions(pos0, n);
    attn_mv9(il, n, pos0);
    layer_attn(il, pos4, n, pos0);
    m9_att_ = 0;
    ts_sum(t_.as<float>(), (size_t) n * E);
    hc_pre(L(il, "hc_ffn_"), hres_.as<float>(), n, true, t_.as<float>());
    layer_moe(il, n);
    ts_sum(t_.as<float>(), (size_t) n * E);
    float * hl = hres_.as<float>() + (size_t) (n - 1) * HW;
    static const bool last_only = !getenv("G9_DIRECT_COMBO") || atoi(getenv("G9_DIRECT_COMBO"));
    if (last_only) {
        k_hc_post_last<<<dim3((E + 255) / 256, c.hc), 256, 0, st_>>>(
            hl, t_.as<float>() + (size_t) (n - 1) * E, q4_inj() + (size_t) (n - 1) * c.hc, mtph_.as<float>(), E);
        hl = mtph_.as<float>();
    } else {
        hc_post(n);
        G9_CK(hipMemcpyAsync(mtph_.p, hl, (size_t) HW * 4, hipMemcpyDeviceToDevice, st_));
    }
    if (!want_logits || (ts_rank_ && !rs_)) return nullptr;
    hc_pre(nx + "hc_head_", hl, 1, false);   // -> xn_ row 0
    if (prof_lm) G9_CK(hipEventRecord(prof_lm, st_));
    const DevMat & Wo = M(q4_lm(f_));
    mtp_nlog_ = rs_ ? c.n_vocab : (int) Wo.L.N;
    if (rs_ && mtp_vocab > 0 && mtp_vocab < c.n_vocab) {
        mtp_nlog_ = std::min<int>((mtp_vocab + 2 * RS_RUN - 1) / (2 * RS_RUN) * (2 * RS_RUN), c.n_vocab);
        rs_lm(xn_.as<float>(), mtplog_.as<float>(), 1, mtp_nlog_);
        return mtplog_.as<float>();
    }
    if (!rs_ && mtp_vocab > 0 && Wo.quant() && Wo.L.n_mat == 1) {   // reduced draft vocab: the first rows of the same matrix (mtp()'s)
        DevMat Wr = Wo;
        if (Wr.L.row) Wr.L.N = std::min<int64_t>(mtp_vocab, Wo.L.N);
        else { Wr.L.N = std::min<int64_t>((mtp_vocab + 63) / 64 * 64, Wo.L.N); Wr.L.n_rg = (Wr.L.N + 63) / 64; }
        mvq(Wr, mtplog_.as<float>());   // q8_ holds xn_ row 0 (k_hc_mix)
        mtp_nlog_ = (int) Wr.L.N;
    } else mv(q4_lm(f_), xn_.as<float>(), E, mtplog_.as<float>(), 1);
    return mtplog_.as<float>();
}

// qwen4 MoE FFN for nt <= mv_cols_ (decode, forward_n) in 3 launches: router + route (k_q4_router), k_q4_gu (experts +
// shared gate / up / SwiGLU -> q8_1), k_q4_down (experts + shared down + weighted sum -> t_). G9_MOE_FUSE=0: layer_moe's
// 9-launch path. False when a tensor's type / layout is not the one the kernels take.
bool Qwen35::q4_moe(int il, int nt) {
    static const bool on = !getenv("G9_MOE_FUSE") || atoi(getenv("G9_MOE_FUSE")) != 0;
    const QwenConfig & c = c_;
    const int E = c.n_embd, F = c.expert_ff, K = c.n_expert_used, NE = c.n_expert;
    if (!on || c.gate_up_merged || K != 8 || F != 512 || E != Q4_E || nt > mv_cols_) return false;
    const DevMat & Wg = M(L(il, "ffn_gate_exps.weight")), & Wu = M(L(il, "ffn_up_exps.weight")), & Wd = M(L(il, "ffn_down_exps.weight"));
    const DevMat & Sg = M(L(il, "ffn_gate_shexp.weight")), & Su = M(L(il, "ffn_up_shexp.weight")), & Sd = M(L(il, "ffn_down_shexp.weight"));
    const ggml_type tg = Wg.L.type, td = Wd.L.type;
    auto kq = [](const DevMat & W, ggml_type t, int64_t K_, int64_t N_) {
        const int G = t == GGML_TYPE_Q6_K ? 2 : 1;
        return !W.L.row && W.L.type == t && W.L.K == K_ && W.L.N == N_ && W.L.rem == 0 && W.L.nsb_full == K_ / (256 * G) && W.L.n_rg == N_ / 64;
    };
    auto q8 = [](const DevMat & W, int64_t K_, int64_t N_) {
        return !W.L.row && W.L.type == GGML_TYPE_Q8_0 && W.L.K == K_ && W.L.N == N_ && W.L.rem == 0 && W.L.nsb_full == K_ / 64 && W.L.n_rg == N_ / 64 && W.L.n_mat == 1;
    };
    auto q8e = [](const DevMat & W, int64_t K_, int64_t N_) {   // Q8_0 routed experts (v4, a matrix an expert)
        return !W.L.row && W.L.type == GGML_TYPE_Q8_0 && W.L.K == K_ && W.L.N == N_ && W.L.rem == 0 && W.L.nsb_full == K_ / 64 && W.L.n_rg == N_ / 64;
    };
    const bool e8 = tg == GGML_TYPE_Q8_0 && td == GGML_TYPE_Q8_0;   // an all-Q8_0 MTP head file
    if (tg == GGML_TYPE_Q6_K) {
        // The fused expert path changes greedy output for Q5_K_XL's all-Q6_K layers.
        // Keep these layers on layer_moe until their fused arithmetic passes identity.
        static const bool requested = getenv("G9_Q6_FUSE") && atoi(getenv("G9_Q6_FUSE")) != 0;
        if (requested) {
            static const int logged = fprintf(stderr, "qwen4: G9_Q6_FUSE requested; Q6_K gate/up use the stock expert path (greedy identity)\n");
            (void) logged;
        }
        return false;
    }
    if (e8) { if (!q8e(Wg, E, F) || !q8e(Wu, E, F) || !q8e(Wd, F, E) || Wg.L.mat_bytes != Wu.L.mat_bytes || Wg.L.rg_bytes != Wu.L.rg_bytes) return false; }
    else {
    if (!(tg == GGML_TYPE_Q4_K || tg == GGML_TYPE_Q5_K) || !(td == GGML_TYPE_Q5_K || td == GGML_TYPE_Q6_K)) return false;
    if (!kq(Wg, tg, E, F) || !kq(Wu, tg, E, F) || Wg.L.mat_bytes != Wu.L.mat_bytes || Wg.L.rg_bytes != Wu.L.rg_bytes || !kq(Wd, td, F, E)) return false;
    }
    const ggml_type ts = Sg.L.type;   // the shared expert: Q8_0, or Q5_K (blk.40, the MTP layer)
    if (ts == GGML_TYPE_Q8_0) { if (!q8(Sg, E, F) || !q8(Su, E, F) || !q8(Sd, F, E)) return false; }
    else if (e8) return false;
    else if (ts != GGML_TYPE_Q5_K || !kq(Sg, ts, E, F) || !kq(Su, ts, E, F) || !kq(Sd, ts, F, E)) return false;
    if (Sg.L.rg_bytes != Su.L.rg_bytes) return false;
    const float * x = xn_.as<float>();
    if (q8_src_ != x) { quantize_q8_1(x, q8_.p, E, nt, st_); q8_src_ = x; }
    int * ids = msel_.as<int>();
    float * wts = (float *) (ids + (size_t) mnb_ * K), * sg = wts + (size_t) mnb_ * K;
    const float prune = q4_moe_prune();
    // G9_Q4_FUSE_RFFM=1 (opt-in, default 0): single-card 64-block cooperative fused Router + MoE (rs::k_ffm_1c),
    // eliminating the 2 CP launch gaps and HBM2 CU drains between k_q4_router_r5 -> k_q4_gu -> k_q4_down.
    if (q4_fuse_rffm() && !rs_ && !comm_ && !split_ && !card_shared && !o_.reader && NE == 256 && nt <= rs::CM &&
            ts == GGML_TYPE_Q8_0 && !e8 && !Wg.L.r11 && !Wu.L.r11 && !Wd.L.r11 && !getenv("G9_MOE_STAT") && !getenv("G9_R5_CHECK")) {
        const float * ws = Vv(L(il, "ffn_gate_inp_shexp.weight"));
        const int rdev = coop_dev_;
#define G9_FFM1_K(G_, D_) (nt == 1 ? rs::k_ffm_1c<G_, D_, 1> : nt == 2 ? rs::k_ffm_1c<G_, D_, 2> : rs::k_ffm_1c<G_, D_, 3>)
        auto * kern1c = tg == GGML_TYPE_Q4_K && td == GGML_TYPE_Q5_K ? G9_FFM1_K(GGML_TYPE_Q4_K, GGML_TYPE_Q5_K)
                      : tg == GGML_TYPE_Q4_K && td == GGML_TYPE_Q6_K ? G9_FFM1_K(GGML_TYPE_Q4_K, GGML_TYPE_Q6_K)
                      : tg == GGML_TYPE_Q5_K && td == GGML_TYPE_Q5_K ? G9_FFM1_K(GGML_TYPE_Q5_K, GGML_TYPE_Q5_K)
                      : tg == GGML_TYPE_Q5_K && td == GGML_TYPE_Q6_K ? G9_FFM1_K(GGML_TYPE_Q5_K, GGML_TYPE_Q6_K) : nullptr;
#undef G9_FFM1_K
        if (ws && kern1c && rdev >= 0 && rdev < 16 && coop_max_resident(rdev, (const void *) kern1c, rs::BT) >= rs::RS_G) {
            if (!rs_bar_.p) { rs_bar_.alloc(rs::RS_BAR); G9_CK(hipMemsetAsync(rs_bar_.p, 0, rs::RS_BAR, st_)); }
            static float * fmb1c[16] = {};
            constexpr size_t N = rs::CM, ny = N * 64 * rs::YR, nh = N * rs::KX * 16 * rs::YR, ns = N * 16 * rs::YR, nd = N * rs::KX * Q4_E, nsd = N * Q4_E;
            if (!fmb1c[rdev]) G9_CK(hipMalloc((void **) &fmb1c[rdev], (ny + nh + ns + nd + nsd) * 4));
            rs::FfmBuf B;
            B.yp = (uint32_t *) fmb1c[rdev]; B.hp = B.yp + ny; B.sp = B.hp + nh; B.dn = (float *) (B.sp + ns); B.sd = B.dn + nd;
            rs::FfnArgs A{};
            const uint4 * Wb_pre = q4_rb16(il);
            A.Wr = Wb_pre ? nullptr : Vv(L(il, "ffn_gate_inp.weight")); A.ws = ws;
            A.Wb = Wb_pre ? Wb_pre : q4_r5_bf16(rdev, il, A.Wr, ws, st_);
            A.gm = Wg.L.mat_bytes; A.gr = Wg.L.rg_bytes; A.um = Wu.L.mat_bytes; A.ur = Wu.L.rg_bytes; A.dm = Wd.L.mat_bytes; A.dr = Wd.L.rg_bytes; A.sgr = Sg.L.rg_bytes; A.sdr = Sd.L.rg_bytes;
            A.Wg = Wg.d; A.Wu = Wu.d; A.Wd = Wd.d;
            A.Wg_p = Wg.exps; A.Wu_p = Wu.exps; A.Wd_p = Wd.exps;
            A.Sg = Sg.mat(0); A.Su = Su.mat(0); A.Sd = Sd.mat(0);
            A.x = x; A.y = (const block_q8_1 *) q8_.p; A.lg = mlog_.as<float>();
            A.ids = ids; A.wts = wts; A.sg = sg; A.out = t_.as<float>();
            A.bar = rs_bar_.as<unsigned>(); A.scale = c.expert_weights_scale;
            A.exp_hits = exp_cache_.hits_ptr(il); A.prune = prune; A.fuse_r5 = 1;
            static const int logged = fprintf(stderr, "qwen4: G9_Q4_FUSE_RFFM=1 active (single-card 64-block k_ffm_1c, first layer %d, nt=%d, bf16=%d, prune=%.3f)\n",
                                              il, nt, (int) (A.Wb != nullptr), (double) prune);
            (void) logged;
            kern1c<<<rs::RS_G, rs::BT, 0, st_>>>(A, B, nt, q4g_gen(rs_gen_ + 1));
            rs_gen_ += 2;
            return true;
        }
    }
    static const bool r1 = !getenv("G9_ROUTE1") || atoi(getenv("G9_ROUTE1")) != 0;   // 0: router and route as 2 launches
    if (r1 && NE <= 256 && nt <= 64)
    {
        const float * ws = Vv(L(il, "ffn_gate_inp_shexp.weight"));
        // decode_batch B > 1: k_q4_router_b reads the router weights once for all columns (G9_ROUTER_B=0: k_q4_router)
        static const bool rb = !getenv("G9_ROUTER_B") || atoi(getenv("G9_ROUTER_B")) != 0;
        const int nrb = (NE + (ws ? 1 : 0) + 3) / 4;
        const int rdev = comm_ ? ts_dev_ : (split_ && stage_ >= 0 ? stages_[stage_]->dev : coop_dev_);
        static const bool r5 = [] {
            if (const char * e = getenv("G9_R5_ROUTER")) return atoi(e) != 0;
            int d = 0; hipDeviceProp_t pr; G9_CK(hipGetDevice(&d)); G9_CK(hipGetDeviceProperties(&pr, d));
            return strncmp(pr.gcnArchName, "gfx900", 6) == 0;
        }();
        const uint4 * Wb_pre = q4_rb16(il);
        if (r5 && NE == 256 && ws && !o_.reader && !split_ && !comm_ && !card_shared &&
                (nt == 1 || (nt > 1 && nt <= 8 && rb && q4_cols()))) {
            const float * W = Wb_pre ? nullptr : Vv(L(il, "ffn_gate_inp.weight"));
            const uint4 * Wb = Wb_pre ? Wb_pre : q4_r5_bf16(rdev, il, W, ws, st_);
            const void * k_r5 = Wb ? (const void *) k_q4_router_r5<true> : (const void *) k_q4_router_r5<false>;
            if (coop_max_resident(rdev, k_r5, 256) >= nt + 1) {
                static const bool check = getenv("G9_R5_CHECK") && atoi(getenv("G9_R5_CHECK")) == 1;
                static const int logged = fprintf(stderr, "qwen4: G9_R5_ROUTER=1 active (first layer %d, nt=%d, bf16=%d, bit check=%d)\n",
                                                  il, nt, (int) (Wb != nullptr), (int) check);
                (void) logged;
                if (Wb) k_q4_router_r5<true><<<64 + nt, 256, 0, st_>>>(W, Wb, x, mlog_.as<float>(), c.expert_weights_scale, ws, ids, wts, sg, nt, prune);
                else k_q4_router_r5<false><<<64 + nt, 256, 0, st_>>>(W, nullptr, x, mlog_.as<float>(), c.expert_weights_scale, ws, ids, wts, sg, nt, prune);
                if (check && W) q4_r5_check(W, x, mlog_.as<float>(), c.expert_weights_scale, ws, ids, wts, sg, msh_.as<int>(), il, nt, st_);
                goto router_done;
            }
        }
        if (Wb_pre) {
            k_router_bf16<<<dim3((NE + 3) / 4, nt), 256, 0, st_>>>(Wb_pre, x, E, NE, mlog_.as<float>());
            k_moe_route2<<<nt, 256, 0, st_>>>(mlog_.as<float>(), NE, K, c.expert_weights_scale, ws, x, E, ids, wts, sg);
        } else if (rb && !o_.reader && q4_cols() && nt > 1 && nt <= 8 &&
                 coop_max_resident(rdev, (const void *) k_q4_router_b, 256) >= nt + 1)
            k_q4_router_b<<<nrb + nt, 256, 0, st_>>>(Vv(L(il, "ffn_gate_inp.weight")), x, NE, mlog_.as<float>(), K, c.expert_weights_scale, ws,
                                                     ids, wts, sg, nrb, nt);
        else
        k_q4_router<<<dim3(nrb, nt), 256, 0, st_>>>(Vv(L(il, "ffn_gate_inp.weight")), x, NE, mlog_.as<float>(), K,
                                                                           c.expert_weights_scale, ws, ids, wts, sg, o_.reader ? 64 : 0);
        router_done:;
    }
    else {
        if (const uint4 * Wb_pre = q4_rb16(il))
            k_router_bf16<<<dim3((NE + 3) / 4, nt), 256, 0, st_>>>(Wb_pre, x, E, NE, mlog_.as<float>());
        else
            k_router_f32<<<dim3((NE + 3) / 4, nt), 256, 0, st_>>>(Vv(L(il, "ffn_gate_inp.weight")), x, E, NE, mlog_.as<float>());
        k_moe_route2<<<nt, 256, 0, st_>>>(mlog_.as<float>(), NE, K, c.expert_weights_scale, Vv(L(il, "ffn_gate_inp_shexp.weight")), x, E, ids, wts, sg);
    }
    {   // G9_MOE_STAT=1 (measurement only, syncs): distinct routed experts a layer step for nt columns, printed at exit
        static const bool stat = getenv("G9_MOE_STAT") != nullptr;
        if (stat) {
            static long long ns[65] = {}, nu[65] = {};
            static bool reg = false;
            if (!reg) { reg = true; atexit([] { for (int n = 1; n <= 64; ++n) if (ns[n]) fprintf(stderr, "moe stat: nt %d: %lld layer steps, %.2f distinct experts a layer step (of %d slots)\n", n, ns[n], (double) nu[n] / ns[n], 8 * n); }); }
            std::vector<int> h((size_t) nt * K);
            G9_CK(hipMemcpyAsync(h.data(), ids, h.size() * sizeof(int), hipMemcpyDeviceToHost, st_));
            G9_CK(hipStreamSynchronize(st_));
            std::sort(h.begin(), h.end());
            if (nt <= 64) { ns[nt] += 1; nu[nt] += std::unique(h.begin(), h.end()) - h.begin(); }
        }
    }
    const int nz = nt * K;
    block_q8_1 * hq = (block_q8_1 *) mhq_.p, * shq = (block_q8_1 *) q8b_.p;
    const block_q8_1 * y8 = (const block_q8_1 *) q8_.p;
    float * out = t_.as<float>();
    // The layout belongs to the weights (also for readers sharing them).
    // Cover every fused width before any v4-only grouped, paired or test path.
    if (Wg.L.r11 || Wu.L.r11 || Wd.L.r11) {
        if (!Wg.L.r11 || !Wu.L.r11 || !Wd.L.r11 || e8 || ts != GGML_TYPE_Q8_0)
            throw std::runtime_error("qwen4: incompatible R11 expert layouts");
        auto * run = nt == 1 ? q4_r11_moe<false> : q4_r11_moe<true>;
        run(nt, Wg, Wu, Wd, Sg, Su, Sd, ids, wts, sg, y8, hq, shq, out, st_);
        return true;
    }
    uint32_t * ehits = exp_cache_.hits_ptr(il);
    const bool cached = Wg.exps != nullptr || Wu.exps != nullptr || Wd.exps != nullptr;
#define Q4_GU(TG_, TS_) k_q4_gu<TG_, TS_><<<dim3(F / 64, nz + nt), 512, 0, st_>>>(Wg.d, Wu.d, Wg.L.mat_bytes, Wg.L.rg_bytes, ids, nz, K,         y8, Sg.mat(0), Su.mat(0), Sg.L.rg_bytes, F, hq, shq, Wg.exps, Wu.exps)
#define Q4_DN(TD_, TS_) k_q4_down<TD_, TS_><<<dim3(E / 64, nt), 64 * (K + 1), 0, st_>>>(Wd.d, Wd.L.mat_bytes, Wd.L.rg_bytes, ids, wts, sg,         K, F, hq, Sd.mat(0), Sd.L.rg_bytes, shq, out, Wd.exps, ehits)
    const bool s8 = ts == GGML_TYPE_Q8_0;
    // q4-slotsmax: decode_batch B > 1 reads each expert's gate / up rows once for all its tokens (k_q4_gu_g, qwen4_slots.inc);
    // G9_GU_G = shared-expert tokens a block (default 2), 0: k_q4_gu
    static const int gug = getenv("G9_GU_G") ? atoi(getenv("G9_GU_G")) : 2;
    static const int gmin = getenv("G9_GU_GMIN") ? atoi(getenv("G9_GU_GMIN")) : 8;   // from B = gmin (B = 2 / 4 lose 4 / 1 %)
    // G9_R3_MOE: 1 both, 2 paired GU only, 3 tiled down only. Keep explicit
    // grouped GU choices. The Q8_0 draft layer is excluded.
    static const int r3 = getenv("G9_R3_MOE") ? atoi(getenv("G9_R3_MOE")) : 0;
    const bool small = !cached && r3 >= 1 && r3 <= 3 && nt >= 2 && nt <= 5 && il < c.n_layer && s8 && !e8 &&
                       !split_ && !comm_ && !o_.reader && !g_q4_slots && q4_cols();
    const bool pair_gu = small && r3 != 3 && (tg == GGML_TYPE_Q4_K || tg == GGML_TYPE_Q5_K) &&
                         !(gug > 0 && nt >= std::max(2, gmin));
    const bool tile_dn = small && r3 != 2;
    if (pair_gu || tile_dn) {
        static const int logged = fprintf(stderr, "qwen4: G9_R3_MOE=%d active (first layer %d, nt=%d, paired GU=%d, tiled down=%d)\n",
                                          r3, il, nt, (int) pair_gu, (int) tile_dn);
        (void) logged;
    }
    static const bool r9 = getenv("G9_R9_VER") && atoi(getenv("G9_R9_VER")) == 1;
    if (!cached && r9 && nt >= 2 && nt <= 5 && il < c.n_layer && s8 && !e8 && !split_ && !comm_ && !rs_ &&
            !o_.reader && !g_q4_slots && q4_cols() && !pair_gu && !(gug > 0 && nt >= std::max(2, gmin)))
        q4_r9_gu(nt, Wg, Wu, ids, y8, Sg, Su, hq, shq, st_);
    else if (!cached && gug > 0 && q4_cols() && nt >= std::max(2, gmin) && nt <= 8 && !e8)
        q4_gu_g(tg, s8, Wg.d, Wu.d, Wg.L.mat_bytes, Wg.L.rg_bytes, ids, nz, K, y8, Sg.mat(0), Su.mat(0), Sg.L.rg_bytes, F, hq, shq, nt, std::min(gug, 8), st_);
    else if (pair_gu) {
        const dim3 grid(F / 64, nz + (nt + 1) / 2);
#define Q4_PAIR(T_) k_q4_gu_pair<T_><<<grid, 512, 0, st_>>>(Wg.d, Wu.d, Wg.L.mat_bytes, Wg.L.rg_bytes, ids, nz, y8, \
                                                           Sg.mat(0), Su.mat(0), Sg.L.rg_bytes, hq, shq)
        if (tg == GGML_TYPE_Q4_K) Q4_PAIR(GGML_TYPE_Q4_K);
        else Q4_PAIR(GGML_TYPE_Q5_K);
#undef Q4_PAIR
    }
    else if (e8) Q4_GU(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
    else if (tg == GGML_TYPE_Q4_K) { if (s8) Q4_GU(GGML_TYPE_Q4_K, GGML_TYPE_Q8_0); else Q4_GU(GGML_TYPE_Q4_K, GGML_TYPE_Q5_K); }
    else { if (s8) Q4_GU(GGML_TYPE_Q5_K, GGML_TYPE_Q8_0); else Q4_GU(GGML_TYPE_Q5_K, GGML_TYPE_Q5_K); }
    if (tile_dn) {
        const dim3 grid(nt, E / 64);
#define Q4_TILE(T_) k_q4_down_tile<T_><<<grid, 576, 0, st_>>>(Wd.d, Wd.L.mat_bytes, Wd.L.rg_bytes, ids, wts, sg, hq, \
                                                             Sd.mat(0), Sd.L.rg_bytes, shq, out)
        if (td == GGML_TYPE_Q5_K) Q4_TILE(GGML_TYPE_Q5_K);
        else Q4_TILE(GGML_TYPE_Q6_K);
#undef Q4_TILE
    }
    else if (e8) Q4_DN(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
    else if (td == GGML_TYPE_Q5_K) { if (s8) Q4_DN(GGML_TYPE_Q5_K, GGML_TYPE_Q8_0); else Q4_DN(GGML_TYPE_Q5_K, GGML_TYPE_Q5_K); }
    else { if (s8) Q4_DN(GGML_TYPE_Q6_K, GGML_TYPE_Q8_0); else Q4_DN(GGML_TYPE_Q6_K, GGML_TYPE_Q5_K); }
#undef Q4_GU
#undef Q4_DN
    return true;
}

// GDN decode: qkv and z are row views of one matrix (attn_qkv_gate): one launch over all its rows into qkv_ (z right after
// the conv_dim qkv rows) instead of two. Each row's arithmetic is the same kernel's, so forward_n (two views, NT columns)
// is unchanged against decode. G9_QKVZ=0: two launches. Returns z (null: not applicable, the caller runs the views).
// q4_qkvz_mat: the checks and the one-time tune entry; the merged matrix, or null (not applicable: run the two views).
// Also the verify's (forward_n) entry point (layer_gdn_n: one mv over nt columns, qkv and z at stride C + inner).
const DevMat * Qwen35::q4_qkvz_mat(int il) {
    static const bool on = !getenv("G9_QKVZ") || atoi(getenv("G9_QKVZ")) != 0;
    const QwenConfig & c = c_;
    if (!on || !c.qwen4 || !fuse_) return nullptr;   // the unfused GDN path reads z_
    const DevMat * Wm = (split_ && il < split_ ? wf_ : w_).find_mat(L(il, "attn_qkv_gate.weight"));   // layer split: the far card's layers in wf_
    const int64_t C = c.conv_dim();
    if (!Wm || !Wm->quant() || Wm->L.row || Wm->L.n_mat != 1 || Wm->L.K != c.n_embd || Wm->L.N != C + c.ssm_inner || C % 64 ||
        qkv_.n < (size_t) Wm->L.N * 4 || mv_splits(*Wm) != 1) return nullptr;
    // the same waves a block as each view gets (mv.hip waves_for), so every row sums in the same order as forward_n's
    // two-view matvecs (check-n): the merged shape gets the views' S in the tune table, once
    static int s_ok = -1;
    if (s_ok < 0) {
        const DevMat & Wq = M(L(il, "attn_qkv.weight")), & Wz = M(L(il, "attn_gate.weight"));
        auto rule = [](const V4Layout & V) {
            static const int64_t target = getenv("G9_WAVES") ? atoi(getenv("G9_WAVES")) : 960;
            int64_t S = std::min<int64_t>(8, std::max<int64_t>(1, (target + V.rgf() - 1) / V.rgf()));
            const int tv = tune_get(TUNE_MV_S, V.type, V.Nf(), V.K);
            if (tv > 0) S = std::min(tv, 8);
            return (int) std::min<int64_t>(S, std::max<int64_t>(1, V.nsb()));
        };
        const int sq = rule(Wq.L), sz = rule(Wz.L);
        s_ok = sq == sz && mv_splits(Wq) == 1 && mv_splits(Wz) == 1 && tune_get(TUNE_MV_S, Wm->L.type, Wm->L.Nf(), Wm->L.K) <= 0 &&
               tune_set("mv_s", std::string(ggml_type_name(Wm->L.type)) + "/" + std::to_string(Wm->L.Nf()) + "x" + std::to_string(Wm->L.K), sq) ? 1 : 0;
        if (rule(Wm->L) != sq) s_ok = 0;
    }
    return s_ok ? Wm : nullptr;
}

float * Qwen35::q4_qkvz(int il) {
    const DevMat * Wm = q4_qkvz_mat(il);
    if (!Wm) return nullptr;
    const QwenConfig & c = c_;
    const int64_t C = c.conv_dim();
    const float * x = xn_.as<float>();
    if (q8_src_ != x) { quantize_q8_1(x, q8_.p, c.n_embd, 1, st_); q8_src_ = x; }
    mvq(*Wm, qkv_.as<float>());
    return qkv_.as<float>() + C;
}
