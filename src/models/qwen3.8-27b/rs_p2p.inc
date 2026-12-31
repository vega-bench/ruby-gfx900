// Two-card exchanges over P2P (G9_RS_P2P; default 2), included by tsplit.inc after TsComm (inside namespace g9). From upstream
// ruby-gfx906 95af337 (one way), made symmetric for two cards that both reach the other's VRAM (two MI25s with a 16 GiB BAR each).
//
// Every TsComm exchange has one writer and one reader per buffer: rank q writes its half and raises its flags in its own buffers,
// rank q^1 polls those flags and reads the half. Through pinned host memory (0) both the writes and the polling reads
// cross PCIe. Here rank q's buffers live in the READER's VRAM (card q^1): the writer's stores go over P2P (posted writes) and the
// reader polls and reads its own memory.
//   G9_RS_P2P=2  (the default) symmetric: both ranks' buffers in the other card's VRAM when each card reaches the other's
//                (else as 1; neither: host memory). Wave 10 on two MI25s: -0.17 to -1.07 ms a decode pass, MTP decode +3.3 %
//   G9_RS_P2P=1  one way (upstream): only the rank whose card reaches the other's (rank 1 when both do); the other rank's stay in host memory
//   G9_RS_P2P=0  nothing here runs: host memory (Wave 9)
//   G9_RS_P2P_LONG=0/1  the long sums' buffers too (lb, lf: k_ts_suml, k_ts_xch, prefill). Default 1 when symmetric, 0 one way:
//                       on two MI25s (Skylake-W, PCIe 3) a 64 KiB - 4 MiB exchange one way is 25 - 35 % slower than through host
//                       memory, symmetric 8 - 14 % faster (p2pbench, wave 10)
// Only pointers change (dbuf, dfl, rb, rf and with LONG lb, lf of a moved rank, as both cards see them, fixed here at start: a decode
// graph freezes them, which is right, qwen4_graph.inc rule 7): every kernel, slot, sequence number, deadline, byte and sum order is the
// host path's. Covers TsComm::sum, ::sum_own, ::join (k_ts_sum, k_ts_sum_own, k_rs_join), k_ffm / k_ffn / k_ffn2's xswap and k_rs_out
// (rb, rf), and with LONG k_ts_suml / k_ts_xch (lb, lf). The copy-engine path of join (G9_RS_DMA) still moves both halves through host
// memory (buf[], host pointers), with the flags where dfl says. err stays in host memory (the host reads it: TsComm::check).
// Ordering is the host path's: the writer stores the data, __threadfence_system, then the flag (system scope); the reader polls the
// flag with a volatile / system-scope acquire load and reads the data after a system fence. The buffers are uncached device memory
// (fine-grained if uncached is refused), so the reader's L2 never holds a line the writer's P2P stores have made stale.
// The tensor split (Qwen3.8-27B, G9_TSPLIT; audited for Wave 10): its exchanges are TsComm::sum only (k_ts_sum in decode, k_ts_suml in a
// prefill chunk, H with G9_TS_F16), all through dbuf / dfl / lb / lf, which p2p_init moves; nothing there runs join's host-pointer staging
// (G9_RS_DMA), and its decode graph (graph27.inc) freezes the moved pointers as the row split's does. Measured on two MI25s in wave 12
// (Qwen3.8-27B UD-Q6_K): 128 tokens of plain decode 5.71 s against 5.79 s, the same text; with MTP even.
// Dedicated async secondary HIP stream + fork/join events per (TsComm, rank) for G9_RS_P2P_OVERLAP=1 (default 0).
// Created once in TsComm::p2p_init() and destroyed in TsComm::p2p_free() so forward passes and HIP graph captures
// never allocate streams/events or call hipSetDevice(). Fork/join via hipEventRecord + hipStreamWaitEvent is natively
// capturable inside hipStreamBeginCapture(st_, hipStreamCaptureModeRelaxed).
struct RsP2pOvl {
    hipStream_t st[2] = {};
    hipEvent_t fork_ev[2] = {}, join_ev[2] = {};
    bool ready = false;
};
static std::mutex g_rs_ovl_mu;
static std::map<const TsComm *, RsP2pOvl> g_rs_ovl;

static bool rs_p2p_overlap_on() {
    static const bool on = getenv("G9_RS_P2P_OVERLAP") && atoi(getenv("G9_RS_P2P_OVERLAP")) != 0;
    return on;
}
static RsP2pOvl * rs_p2p_ovl(const TsComm * c) {
    if (!c) return nullptr;
    std::lock_guard<std::mutex> lk(g_rs_ovl_mu);
    auto it = g_rs_ovl.find(c);
    return (it != g_rs_ovl.end() && it->second.ready) ? &it->second : nullptr;
}
static void rs_p2p_ovl_init(const TsComm * c) {
    if (!c || !rs_p2p_overlap_on()) return;
    RsP2pOvl o{};
    for (int q = 0; q < 2; ++q) {
        G9_CK(hipSetDevice(c->dev[q]));
        G9_CK(hipStreamCreateWithFlags(&o.st[q], hipStreamNonBlocking));
        G9_CK(hipEventCreateWithFlags(&o.fork_ev[q], hipEventDisableTiming));
        G9_CK(hipEventCreateWithFlags(&o.join_ev[q], hipEventDisableTiming));
    }
    o.ready = true;
    {
        std::lock_guard<std::mutex> lk(g_rs_ovl_mu);
        g_rs_ovl[c] = o;
    }
    G9_CK(hipSetDevice(c->dev[0]));
    fprintf(stderr, "g9: G9_RS_P2P_OVERLAP=1: dedicated async P2P overlap streams ready on cards %d,%d\n", c->dev[0], c->dev[1]);
}
static void rs_p2p_ovl_free(const TsComm * c) {
    if (!c) return;
    RsP2pOvl o{};
    {
        std::lock_guard<std::mutex> lk(g_rs_ovl_mu);
        auto it = g_rs_ovl.find(c);
        if (it == g_rs_ovl.end()) return;
        o = it->second;
        g_rs_ovl.erase(it);
    }
    for (int q = 0; q < 2; ++q) {
        (void) hipSetDevice(c->dev[q]);
        if (o.fork_ev[q]) (void) hipEventDestroy(o.fork_ev[q]);
        if (o.join_ev[q]) (void) hipEventDestroy(o.join_ev[q]);
        if (o.st[q])      (void) hipStreamDestroy(o.st[q]);
    }
}

inline void TsComm::p2p_init() {
    rs_p2p_ovl_init(this);
    const char * e = getenv("G9_RS_P2P");
    const int want = e ? atoi(e) : 2;   // unset: symmetric, on the row split (wave 10) and the tensor split (wave 12)
    if (want <= 0) return;
    int can[2] = {0, 0};   // can[r]: rank r's card reaches the other card's VRAM
    for (int r = 0; r < 2; ++r)
        if (dev[0] == dev[1] || hipDeviceCanAccessPeer(&can[r], dev[r], dev[r ^ 1]) != hipSuccess) { (void) hipGetLastError(); can[r] = 0; }
    bool mv[2] = {false, false};   // rank q's buffers move into card q^1's VRAM
    if (want >= 2 && can[0] && can[1]) mv[0] = mv[1] = true;
    else if (can[1]) mv[1] = true;
    else if (can[0]) mv[0] = true;
    if (!mv[0] && !mv[1]) {
        if (e) fprintf(stderr, "g9: G9_RS_P2P: neither card reaches the other's memory (can-access-peer %d->%d %d, %d->%d %d): exchanges through host memory\n",
                dev[0], dev[1], can[0], dev[1], dev[0], can[1]);
        return;
    }
    const char * le = getenv("G9_RS_P2P_LONG");
    const bool lng = lbuf[0] && lbuf[1] && (le ? atoi(le) != 0 : mv[0] && mv[1]);
    // a rank's region: dbuf (2 slots), its flags (2 slots), rb, rf, and with lng lb (2 slots), lf (2 slots). All multiples of 1 KiB
    const size_t nb = 2 * TS_FLOATS * 4, nf = (size_t) 2 * TS_NB * TS_FS * 4, nr = RS_INTS * 4, nrf = RS_FLAGS * 4;
    const size_t nl = lng ? 2 * TSL_FLOATS * 4 : 0, nlf = lng ? 2 * LF_INTS * 4 : 0, all = nb + nf + nr + nrf + nl + nlf;
    for (int q = 0; q < 2; ++q) {
        if (!mv[q]) continue;
        const int w = dev[q], h = dev[q ^ 1];   // writer's card, holder's (reader's) card
        G9_CK(hipSetDevice(w));
        const hipError_t pe = hipDeviceEnablePeerAccess(h, 0);
        (void) hipGetLastError();
        if (pe != hipSuccess && pe != hipErrorPeerAccessAlreadyEnabled) {
            fprintf(stderr, "g9: G9_RS_P2P: card %d refused peer access to card %d (%s): rank %d's exchanges through host memory\n", w, h,
                    hipGetErrorString(pe), q);
            continue;
        }
        G9_CK(hipSetDevice(h));
        void * p = nullptr;
        const char * kind = "uncached";
#ifdef hipDeviceMallocUncached
        if (hipExtMallocWithFlags(&p, all, hipDeviceMallocUncached) != hipSuccess) { (void) hipGetLastError(); p = nullptr; }
#endif
        if (!p) {
            kind = "fine-grained";
            if (hipExtMallocWithFlags(&p, all, hipDeviceMallocFinegrained) != hipSuccess) {
                (void) hipGetLastError();
                fprintf(stderr, "g9: G9_RS_P2P: no uncached / fine-grained memory on card %d: rank %d's exchanges through host memory\n", h, q);
                continue;
            }
        }
        G9_CK(hipMemset(p, 0, all));   // flags and sequence numbers start at 0 as the host buffers' (k_ffn2's flags live in rb)
        G9_CK(hipDeviceSynchronize());
        if (w != h && ts_probe_enabled()) {
            const LinkProbeResult pr = probe_gpu_link(w, h, p, p, all);
            if (!pr.ok) {
                fprintf(stderr, "g9: G9_RS_P2P: startup probe failed for rank %d (card %d -> card %d, %s): %s — falling back to host memory\n",
                        q, w, h, kind, pr.detail.c_str());
                (void) hipSetDevice(h);
                (void) hipFree(p);
                continue;
            }
        }
        p2p_mem[q] = p; p2p[q] = true;
        char * c = (char *) p;
        for (int r = 0; r < 2; ++r) {   // the same address on both cards (the writer maps the holder's memory at the holder's addresses)
            dbuf[r][q] = (float *) c;
            dfl[r][q] = (int *) (c + nb);
            rb[r][q] = (int *) (c + nb + nf);
            rf[r][q] = (int *) (c + nb + nf + nr);
            if (lng) {
                lb[r][q] = (float *) (c + nb + nf + nr + nrf);
                lf[r][q] = (int *) (c + nb + nf + nr + nrf + nl);
            }
        }
        fprintf(stderr, "g9: G9_RS_P2P: rank %d (card %d) writes its halves and flags into card %d's VRAM (%s, %.1f MiB%s)\n", q, w, h, kind,
                all / 1048576.0, lng ? ", long sums too" : "");
    }
    p2p_long = lng && (p2p[0] || p2p[1]);
    fprintf(stderr, "g9: G9_RS_P2P=%d: %s (can-access-peer %d->%d %d, %d->%d %d)\n", want,
            p2p[0] && p2p[1] ? "symmetric" : p2p[0] || p2p[1] ? "one way" : "host memory", dev[0], dev[1], can[0], dev[1], dev[0], can[1]);
    G9_CK(hipSetDevice(dev[0]));
}
inline void TsComm::p2p_free() {
    rs_p2p_ovl_free(this);
    for (int q = 0; q < 2; ++q) {
        if (!p2p_mem[q]) continue;
        (void) hipSetDevice(dev[q ^ 1]);
        (void) hipFree(p2p_mem[q]);
        p2p_mem[q] = nullptr;
    }
}
