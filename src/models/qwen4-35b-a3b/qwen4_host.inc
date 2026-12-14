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

void Qwen35::hc_pre(const std::string & p, float * R, int nt, bool inject, const float * bo) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, HW = c.hcw(), RK = c.hc_rank;
    const std::string dn = p + (inject ? "down_inject.weight" : "down.weight");
    const DevMat & Wd = M(dn), & Wu = M(p + "up.weight");
    const int NL = (int) Wd.L.N;   // rank (+ hc inject rows)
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
        static const bool hf = !getenv("G9_HC_F") || atoi(getenv("G9_HC_F")) != 0;   // one column: k_q4_hcf (one launch); G9_HC_F=0 off
        // one card only (layer split and tensor split keep the two launches: not tested with k_q4_hcf)
        if (hf && !card_shared && nt == 1 && m == 3 && split_ == 0 && (!comm_ || rs_) && Wd.L.n_rg * 12 >= Q4_E / 64 && Wd.L.n_rg * 12 <= 60) {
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
        } else if (const bool fnk = nt <= q4_hc_fn() && inject && !card_shared && split_ == 0 && (!comm_ || rs_) && Wd.L.n_rg == 5;
                   q4_cols() && nt > 1 && m == 3 && q4_hc_b() && (nt <= 8 || (nt <= NMAX && fnk))) {
            // q4-slotsmax: the down half for all B columns at once (k_hc_norm_b + k_hc_down_b, qwen4_slots.inc), then k_q4_hcup
            // (2 .. 8 columns; 9 .. NMAX: k_hcfn only, else the C-column launches below)
            block_q8_1 * yqd = (block_q8_1 *) hgate_.p;   // [nt][hc][E / 32] q8_1 (hgate_ is the unfused path's; not used here)
            if (fnk) {
                // row split, from cs columns: each card mixes half of the columns (card 0 the first ceil(nt / 2)), applies the
                // other half's inject to its copy of R, and k_hcfn swaps xo and the new injects (HcCs). Same sums in the same
                // order, bit-identical. Two MI25s, UD-Q4_K_XL: G9_HC_CS=N switches it on from N columns (N >= 4), 0: off;
                // default 5 on gfx900 (4 loses to swap overhead; 5..16 win), off on other GPUs (untested).
                static const int cs = getenv("G9_HC_CS") ? atoi(getenv("G9_HC_CS")) : [] {
                    int d = 0; hipDeviceProp_t pr; G9_CK(hipGetDevice(&d)); G9_CK(hipGetDeviceProperties(&pr, d));
                    return strncmp(pr.gcnArchName, "gfx900", 6) == 0 ? 5 : 0;
                }();
                static_assert(Qwen35::NMAX == 16 && HC_FS == TS_FS && HC_OFF >= 60 * 1024 && (1 << 17) - HC_OFF >= 32 * HC_CAP
                              && ((Qwen35::NMAX + 1) / 2) * 64 + ((Qwen35::NMAX + 1) / 2) * Q4_HC <= HC_CAP, "k_hcfn swap slots");
                HcCs X{};
                int nr = nt, c0 = 0;
                if (cs >= 4 && nt >= cs && rs_ && comm_) {
                    const int r = ts_rank_, n0 = (nt + 1) / 2;
                    TsComm & CM = *comm_;
                    c0 = r ? n0 : 0; nr = r ? nt - n0 : n0;
                    X.on = 1; X.p0 = r ? 0 : n0; X.np = nt - nr; X.seq = (int) ++CM.seq2[r];
                    X.R = R; X.bo = bo; X.inj = io; X.xo = xo; X.qo = qo; X.inj_new = inn;
                    X.mine = CM.rb[r][r]; X.other = CM.rb[r][r ^ 1]; X.fm = CM.rf[r][r]; X.fo = CM.rf[r][r ^ 1];
                    X.err = CM.derr[r]; X.lim = CM.limit[r];
                }
                float * Rc = R + (size_t) c0 * Q4_HC * E;
                const float * boc = bo ? bo + (size_t) c0 * E : nullptr;
                float * ioc = io + (size_t) c0 * Q4_HC, * innc = inn + (size_t) c0 * Q4_HC, * xoc = xo + (size_t) c0 * E;
                block_q8_1 * qoc = qo + (size_t) c0 * (E / 32);
#define Q4_FN(N_) case N_: k_hcfn<N_><<<60, 256, 0, st_>>>(Wd.mat(0), Wd.L.rg_bytes, Wu.mat(0), Wu.L.rg_bytes, Rc, boc, ioc, innc, nw, yqd, hl, \
                    (int64_t) nr * NL, NL, sc, c.eps, (block_q8_1 *) q8b_.p, xoc, qoc, X); break;
                switch (nr) { Q4_FN(2) Q4_FN(3) Q4_FN(4) Q4_FN(5) Q4_FN(6) Q4_FN(7) Q4_FN(8) Q4_FN(9) Q4_FN(10) Q4_FN(11) Q4_FN(12)
                              Q4_FN(13) Q4_FN(14) Q4_FN(15) default: Q4_FN(16) }
#undef Q4_FN
                hinj_p_ ^= 1;
                q8_src_ = xn_.as<float>();
                return;
            }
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
        mv_q8(Wd, 0, q8_.p, HW / QK8, hli_.as<float>(), NL, nt, st_, ks, (int64_t) nt * NL);
        k_hc_lo2<<<nt, RK, 0, st_>>>(hli_.as<float>(), ks, (int64_t) nt * NL, NL, RK, c.hc, (block_q8_1 *) q8b_.p,
                                    inject ? q4_inj() : nullptr);
        mv_q8(Wu, 0, q8b_.p, RK / QK8, hgate_.as<float>(), Wu.L.N, nt, st_);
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
    k_hc_bcast<<<dim3((E + 255) / 256, nt), 256, 0, st_>>>(xn_.as<float>(), hres_.as<float>(), E, c_.hc);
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

// G9_PLE_PF (default 1): ple_prep asks the kernel to read the pages of the rows the gather will need (MADV_WILLNEED, no
// wait), so the reads run in parallel while the host launches the layers before the PLE layer. Measured before: a run
// whose table pages had left the page cache spent 5.4 ms a token in the gather (tg128 85 -> 54 tok/s).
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

void Qwen35::ple_prep(const int32_t * toks, int n) {
    const QwenConfig & c = c_;
    const int NP = c.ple_ngram - 1;
    ple_all_.resize((size_t) NP + n);
    for (int j = 0; j < NP; ++j) ple_all_[j] = ptok_[j];
    for (int i = 0; i < n; ++i) ple_all_[NP + i] = toks && toks[i] >= 0 ? toks[i] : c.ple_img;
    ple_n_ = n;
    if (pla_need_) return;   // a prefill chunk: ple_ahead's thread asks
    if (q4_ple_pf() && pemb_t_ && n <= 64) {
        const auto t0 = std::chrono::steady_clock::now();
        q4_ple_want(c, *pemb_t_, (pf_ ? *pf_ : f_).data(*pemb_t_), ple_all_.data(), 0, n);
        q4_table_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    }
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

void Qwen35::ple_apply(int nt, const int * slots) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, HW = c.hcw(), HN = (c.ple_conv - 1) * c.ple_ngram;
    const std::string p = L(c.ple_layer, "ple_");
    if (ple_n_ > 0) ple_gather();   // here, not in ple_prep: the GPU runs the layers before this meanwhile
    mv(p + "key.weight", pemb_.as<float>(), E, pkey_.as<float>(), nt);     // BF16: mv_f32 (decode), GEMM (prefill)
    mv(p + "value.weight", pemb_.as<float>(), E, pval_.as<float>(), nt);
    k_ple_gate<256><<<dim3(c.hc, nt), 256, 0, st_>>>(pkey_.as<float>(), pval_.as<float>(), hres_.as<float>(), Vv(p + "norm_key.weight"),
        Vv(p + "norm_query.weight"), Vv(p + "norm_conv.weight"), pg_.as<float>(), pn_.as<float>(), E, c.eps);
    if (slots) {   // decode_batch: each column's conv over its own slot's history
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
    k_ple_conv<<<(HW + 255) / 256, 256, 0, st_>>>(pn_.as<float>(), pg_.as<float>(), pconv_.as<float>() + (size_t) pcp_ * HN * HW,
        Vv(p + "conv1d.weight"), hres_.as<float>(), nt, HW, c.ple_conv, c.ple_ngram);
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
void Qwen35::qsa_index(int il, int nt, int pbase) {
    const QwenConfig & c = c_;
    const int DI = c.idx_dim, P = c.idx_pool;
    mv(L(il, "indexer.k_proj.weight"), xn_.as<float>(), c.n_embd, kidx_.as<float>(), nt);   // BF16: mv_f32, q8_ untouched
    k_idx_raw<<<nt, DI, 0, st_>>>(kidx_.as<float>(), ik_[il].as<__half>(), pbase, DI, qsa_W_);
    const int j0 = pbase / P, j1 = (pbase + nt) / P;
    if (j1 > j0) {
        RopeP rp{powf(c.rope_base, -2.0f / c.rope_dims), c.rope_dims, {c.rope_sections[0], c.rope_sections[1], c.rope_sections[2], c.rope_sections[3]}};
        k_idx_pool<<<j1 - j0, 128, 0, st_>>>(ik_[il].as<__half>(), Vv(L(il, "indexer.k_norm.weight")), ip_[il].as<__half>(), j0, P, DI,
                                             c.eps, rp, pos_off_, qsa_W_, q4_pool_pos_.as<int>());
    }
    // the selection itself: q4_attn (qwen4_qsa.inc)
}

void Qwen35::q4_body(int nt, const int pos4[4], int pbase, int mode) {
    const QwenConfig & c = c_;
    const int HW = c.hcw();
    const int lim = c.idx_pool > 0 ? c.idx_topk + c.idx_pool - 1 : o_.n_ctx;   // dense == upstream's selection up to here
    if (pbase + nt > lim && !qsa_dense_ && !qsa_on_)
        throw std::runtime_error("qwen4: past " + std::to_string(lim) + " tokens QSA selects blocks (phase 2, not drafted; G9_QSA_DENSE=1 runs dense)");
    q4_record_pool_positions(pbase, nt);
    // each block's combine (R += out 2 sigmoid(inject)) runs inside the next mixer's norm (hc_pre bo); PLE needs it first
    const float * pend = nullptr;
    part(-nt);
    for (int il = 0; il < c.n_layer; ++il) {
        if (il && mode == 2) pf_yield(true);
        if (il == c.ple_layer) { if (pend) hc_post(nt); pend = nullptr; ple_apply(nt); }
        if (split_ && il == split_) {   // the combine first (as for PLE), then the hc residual crosses
            if (pend) hc_post(nt);
            pend = nullptr;
            hop(hres_, (size_t) nt * HW * 4);
            if (mode == 2 && gemm_) gemm_->begin();
        }
        part(POTHER);
        hc_pre(L(il, "hc_attn_"), hres_.as<float>(), nt, true, pend);
        dfl_tap(il, nt);
        part(PMIX);
        if (c.is_recr[il]) {
            if (mode == 0) layer_gdn(il); else if (mode == 1) layer_gdn_n(il, nt); else layer_gdn_pf(il, nt);
        } else {
            if (idx_on_) qsa_index(il, nt, pbase);
            layer_attn(il, pos4, nt, pbase);
        }
        part(c.is_recr[il] ? PGDN : PATT);
        ts_sum(t_.as<float>(), (size_t) nt * c.n_embd);
        hc_pre(L(il, "hc_ffn_"), hres_.as<float>(), nt, true, t_.as<float>());
        part(PMIX);
        layer_moe(il, nt);
        part(PFFN);
        ts_sum(t_.as<float>(), (size_t) nt * c.n_embd);
        pend = t_.as<float>();
    }
    hc_pre("output_hc_", hres_.as<float>(), nt, false, pend);   // the final mixer is the output norm -> xn_ (R combined in place)
    G9_CK(hipMemcpyAsync(hbuf_.p, hres_.p, (size_t) nt * HW * 4, hipMemcpyDeviceToDevice, st_));   // the MTP h (the final residual)
    part(PMIX, true);
}

// G9_HC_CV (default 1): hc mixer columns a block in the MTP verify (forward_n) and a multi-pair draft step: the weights
// are read once for C columns (k_q4_hcdown / k_q4_hcup C > 1, decode_batch's; each column's sums are the C = 1 kernel's)
static int q4_hc_cv() { static const int v = getenv("G9_HC_CV") ? std::max(1, atoi(getenv("G9_HC_CV"))) : 1; return v; }
struct HcCols { int & m; int v; HcCols(int & m_, int nv) : m(m_), v(m_) { m = nv; } ~HcCols() { m = v; } };

const float * Qwen35::q4_decode(int token, const float * embd, const int * pos4in) {
    const QwenConfig & c = c_;
    const int E = c.n_embd;
    if (n_past_ + 1 > o_.n_ctx) throw std::runtime_error("qwen4: context full");
    if (token >= 0) { embed_row(f_, *emb_, token, hrow_.data()); embd = hrow_.data(); }
    go_far();
    q4_embed(embd, 1);
    int pos4[4] = {n_past_ + pos_off_, n_past_ + pos_off_, n_past_ + pos_off_, n_past_ + pos_off_};
    if (pos4in) for (int i = 0; i < 4; ++i) pos4[i] = pos4in[i];
    const int32_t tk = token;
    if (c.ple_layer >= 0) ple_prep(&tk, 1);
    q4_body(1, pos4, n_past_, 0);
    mv(q4_lm(f_), xn_.as<float>(), E, logits_.as<float>());
    if (c.ple_layer >= 0) ple_commit(&tk, 1);
    dfl_feed(0, 1, n_past_);
    ++n_past_;
    kvh_flush();
    return logits_.as<float>();
}

void Qwen35::q4_forward_n(const int32_t * toks, int n) {
    const QwenConfig & c = c_;
    const int E = c.n_embd;
    if (n < 1 || n > NMAX) throw std::runtime_error("qwen4: forward_n 1..NMAX tokens");
    if (n_past_ + n > o_.n_ctx) throw std::runtime_error("qwen4: context full");
    for (int i = 0; i < n; ++i) embed_row(f_, *emb_, toks[i], hrow_.data() + (size_t) i * E);
    go_far();
    q4_embed(hrow_.data(), n);
    fwd_toks_.assign(toks, toks + n);
    if (c.ple_layer >= 0) ple_prep(toks, n);
    const int pp0 = n_past_ + pos_off_;
    int pos4[4] = {pp0, pp0, pp0, pp0};
    {
        HcCols hc(hcc_, q4_hc_cv());
        q4_body(n, pos4, n_past_, 1);
    }
    if (prof_lm) G9_CK(hipEventRecord(prof_lm, st_));
    mv(q4_lm(f_), xn_.as<float>(), E, logits_.as<float>(), n);
    last_n_ = n;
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
            if (s + k == n && k > 1) G9_CK(hipMemcpyAsync(logits_.p, logits_n(k - 1), (size_t) V * 4, hipMemcpyDeviceToDevice, st_));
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
        if (c.ple_layer >= 0) ple_commit(toks + s, P);
        if (all_logits)
            for (int r = 0; r < P; r += NMAX) {
                const int k = std::min(NMAX, P - r);
                mv(q4_lm(f_), xn_.as<float>() + (size_t) r * E, E, logits_.as<float>(), k);
                if (rs_) for (int i = 0; i < k; ++i) rs_row(false, (int64_t) i * V, all_logits + (size_t) (s + r + i) * V);
                else if (!ts_rank_) G9_CK(hipMemcpyAsync(all_logits + (size_t) (s + r) * V, logits_.p, (size_t) k * V * 4, hipMemcpyDeviceToHost, st_));
                G9_CK(hipStreamSynchronize(st_));
            }
        if (s + P == n) mv(q4_lm(f_), xn_.as<float>() + (size_t) (P - 1) * E, E, logits_.as<float>(), 1);   // before the MTP pass reuses xn_
        if (mtp_on_ && mtp_pairs) pairs(hbuf_.as<float>(), P, toks + s, n_past_);
        if (n - s - P < 2048) dfl_feed(0, P, n_past_);   // a chunk whose rows all leave the drafter's window: skipped
        n_past_ += P;
        kvh_flush();
    }
    last_n_ = 0;
    return logits_.as<float>();
}

// graph_mtp: per stream s, res_s = eh_proj . [rms(e) enorm ; rms(h_s) hnorm_s] (one column a (token, stream)), then the
// QSA + MoE layer with its mixers; its residual (hc E) is the next draft step's h (mtp_h()); logits: the nextn.hc_head
// mixer on the last pair, then the trunk lm head.
const float * Qwen35::q4_mtp(const float * h, const int32_t * toks, int n, int pos0, bool want_logits, const float * embd) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, HW = c.hcw(), il = c.n_layer, NC = n * c.hc;
    if (!mtp_on_) throw std::runtime_error("qwen4: no MTP head loaded");
    if (n < 1 || n > std::max(NMAX, pm_)) throw std::runtime_error("qwen4: mtp 1..NMAX (prefill: chunk) pairs");
    const int lim = c.idx_pool > 0 ? c.idx_topk + c.idx_pool - 1 : o_.n_ctx;
    if (pos0 + n > lim && !qsa_dense_ && !qsa_on_) throw std::runtime_error("qwen4: MTP past the dense-exact range (QSA phase 2)");
    if (!embd) { for (int i = 0; i < n; ++i) embed_row(f_, *emb_, toks[i], hrow_.data() + (size_t) i * E); embd = hrow_.data(); }
    mtp_upload(embd, n);
    const std::string nx = "blk." + std::to_string(il) + ".nextn.";
    h = ts_h(h, (size_t) n * HW);
    k_mtp_cat<256><<<dim3(c.hc, n), 256, 0, st_>>>(mtpe_.as<float>(), Vv(nx + "enorm.weight"), h, Vv(nx + "hnorm.weight"), cat_.as<float>(), E, c.eps);
    // the output rows (t, s) are the residual's layout. A decode's pairs (n <= NMAX: up to 4 NMAX columns) go through matvecs
    // of mv_cols_ columns: past mv_cols_ a call, mv() takes the prefill's path (the whole matrix to fp16, then a rocBLAS GEMM),
    // about 0.75 ms more on gfx900 for each head call with 3 or more pairs (rocprof, MTP code: a draft step 1.18 -> 0.98 ms
    // on average, 151.9 -> 154.3 tok/s). A prefill chunk's pairs keep the GEMM.
    const int ehc = n <= NMAX ? mv_cols_ : mnb_;
    for (int r = 0; r < NC; r += ehc)
        mv(nx + "eh_proj.weight", cat_.as<float>() + (size_t) r * 2 * E, 2 * E, hres_.as<float>() + (size_t) r * E, std::min(ehc, NC - r));
    int pos4[4] = {pos0 + pos_off_, pos0 + pos_off_, pos0 + pos_off_, pos0 + pos_off_};
    HcCols hcv(hcc_, q4_hc_cv());
    hc_pre(L(il, "hc_attn_"), hres_.as<float>(), n, true);
    q4_record_pool_positions(pos0, n);
    if (idx_on_) qsa_index(il, n, pos0);
    layer_attn(il, pos4, n, pos0);
    ts_sum(t_.as<float>(), (size_t) n * E);
    hc_pre(L(il, "hc_ffn_"), hres_.as<float>(), n, true, t_.as<float>());
    layer_moe(il, n);
    ts_sum(t_.as<float>(), (size_t) n * E);
    hc_post(n);
    float * hl = hres_.as<float>() + (size_t) (n - 1) * HW;
    G9_CK(hipMemcpyAsync(mtph_.p, hl, (size_t) HW * 4, hipMemcpyDeviceToDevice, st_));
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
    static const bool r1 = !getenv("G9_ROUTE1") || atoi(getenv("G9_ROUTE1")) != 0;   // 0: router and route as 2 launches
    if (r1 && NE <= 256 && nt <= 64)
    {
        const float * ws = Vv(L(il, "ffn_gate_inp_shexp.weight"));
        // decode_batch B > 1: k_q4_router_b reads the router weights once for all columns (G9_ROUTER_B=0: k_q4_router)
        static const bool rb = !getenv("G9_ROUTER_B") || atoi(getenv("G9_ROUTER_B")) != 0;
        const int nrb = (NE + (ws ? 1 : 0) + 3) / 4;
        if (rb && !o_.reader && q4_cols() && nt > 1 && nt <= 8)
            k_q4_router_b<<<nrb + nt, 256, 0, st_>>>(Vv(L(il, "ffn_gate_inp.weight")), x, NE, mlog_.as<float>(), K, c.expert_weights_scale, ws,
                                                     ids, wts, sg, nrb, nt);
        else
        k_q4_router<<<dim3(nrb, nt), 256, 0, st_>>>(Vv(L(il, "ffn_gate_inp.weight")), x, NE, mlog_.as<float>(), K,
                                                                           c.expert_weights_scale, ws, ids, wts, sg, o_.reader ? 64 : 0);
    }
    else {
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
#define Q4_GU(TG_, TS_) k_q4_gu<TG_, TS_><<<dim3(F / 64, nz + nt), 512, 0, st_>>>(Wg.d, Wu.d, Wg.L.mat_bytes, Wg.L.rg_bytes, ids, nz, K,         y8, Sg.mat(0), Su.mat(0), Sg.L.rg_bytes, F, hq, shq)
#define Q4_DN(TD_, TS_) k_q4_down<TD_, TS_><<<dim3(E / 64, nt), 64 * (K + 1), 0, st_>>>(Wd.d, Wd.L.mat_bytes, Wd.L.rg_bytes, ids, wts, sg,         K, F, hq, Sd.mat(0), Sd.L.rg_bytes, shq, out)
    const bool s8 = ts == GGML_TYPE_Q8_0;
    // q4-slotsmax: decode_batch B > 1 reads each expert's gate / up rows once for all its tokens (k_q4_gu_g, qwen4_slots.inc);
    // G9_GU_G = shared-expert tokens a block (default 2), 0: k_q4_gu
    static const int gug = getenv("G9_GU_G") ? atoi(getenv("G9_GU_G")) : 2;
    static const int gmin = getenv("G9_GU_GMIN") ? atoi(getenv("G9_GU_GMIN")) : 8;   // from B = gmin (B = 2 / 4 lose 4 / 1 %)
    if (gug > 0 && q4_cols() && nt >= std::max(2, gmin) && nt <= 8 && !e8)
        q4_gu_g(tg, s8, Wg.d, Wu.d, Wg.L.mat_bytes, Wg.L.rg_bytes, ids, nz, K, y8, Sg.mat(0), Su.mat(0), Sg.L.rg_bytes, F, hq, shq, nt, std::min(gug, 8), st_);
    else if (e8) Q4_GU(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
    else if (tg == GGML_TYPE_Q4_K) { if (s8) Q4_GU(GGML_TYPE_Q4_K, GGML_TYPE_Q8_0); else Q4_GU(GGML_TYPE_Q4_K, GGML_TYPE_Q5_K); }
    else { if (s8) Q4_GU(GGML_TYPE_Q5_K, GGML_TYPE_Q8_0); else Q4_GU(GGML_TYPE_Q5_K, GGML_TYPE_Q5_K); }
    if (e8) Q4_DN(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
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
