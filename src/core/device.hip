#include "device.h"
#include <cctype>
#include <mutex>
#include <vector>

namespace g9 {

size_t device_free_bytes() {
    size_t f = 0, t = 0;
    G9_CK(hipMemGetInfo(&f, &t));
    return f;
}

void out_of_vram(size_t bytes) {
    size_t f = 0, t = 0;
    int dev = -1;
    (void) hipMemGetInfo(&f, &t);
    (void) hipGetDevice(&dev);   // a layer split uses two cards: say which one ran out (audit2-split finding 4)
    fprintf(stderr, "\nout of GPU memory on card %d: needed %.0f MB more, %.0f MB free of %.1f GB.\n"
                    "  Try a smaller --ctx, --kv q8_0 (half the KV cache), fewer --slots, --mtp 0, or a smaller quant.\n",
            dev, bytes / 1048576.0, f / 1048576.0, t / 1e9);
    exit(2);
}

size_t device_total_bytes() {
    size_t f = 0, t = 0;
    G9_CK(hipMemGetInfo(&f, &t));
    return t;
}

namespace {
constexpr int kVramAuditMaxDevs = 16;
struct VramAuditState {
    std::mutex mu;
    bool has_prev[kVramAuditMaxDevs] = {};
    size_t prev_used[kVramAuditMaxDevs] = {};
};
VramAuditState & vram_audit_state() {
    static VramAuditState s;
    return s;
}
} // namespace

bool vram_audit_enabled() {
    static const bool on = [] {
        const char * e = getenv("G9_VRAM_AUDIT");
        return e && *e && atoi(e) != 0;
    }();
    return on;
}

void vram_audit_reset(int dev) {
    if (!vram_audit_enabled()) return;
    VramAuditState & st = vram_audit_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (dev < 0) {
        for (int i = 0; i < kVramAuditMaxDevs; ++i) {
            st.has_prev[i] = false;
            st.prev_used[i] = 0;
        }
    } else if (dev < kVramAuditMaxDevs) {
        st.has_prev[dev] = false;
        st.prev_used[dev] = 0;
    }
}

void vram_audit_mark(const char * tag, int dev) {
    if (!vram_audit_enabled()) return;
    DeviceScope sc(dev, "vram-audit");
    if (!sc.ok) return;
    size_t free_b = 0, total_b = 0;
    if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) {
        (void) hipGetLastError();
        sc.restore();
        return;
    }
    const int card = sc.dev;
    sc.restore();
    const size_t used_b = total_b >= free_b ? (total_b - free_b) : 0;
    double delta_mib = 0.0;
    if (card >= 0 && card < kVramAuditMaxDevs) {
        VramAuditState & st = vram_audit_state();
        std::lock_guard<std::mutex> lk(st.mu);
        if (st.has_prev[card]) {
            delta_mib = ((double) used_b - (double) st.prev_used[card]) / 1048576.0;
        }
        st.prev_used[card] = used_b;
        st.has_prev[card] = true;
    }
    fprintf(stderr, "[vram-audit] card %d | %s: used=%.1f MiB (delta=%+.1f MiB) | free=%.1f / %.1f MiB\n",
            card, tag ? tag : "", used_b / 1048576.0, delta_mib, free_b / 1048576.0, total_b / 1048576.0);
}

// "gfx908:sramecc+:xnack-" / "gfx906" / "gfx90a:xnack-:sramecc-": the arch token, then the features in any order. A
// feature the driver did not state stays unknown: it is left out of the target string, not reported as off.
static void parse_target(const std::string & raw, DeviceCaps & c) {
    size_t p = raw.find("gfx");
    if (p == std::string::npos) return;
    size_t e = p + 3;
    while (e < raw.size() && (isdigit((unsigned char) raw[e]) || isalpha((unsigned char) raw[e]))) ++e;
    c.arch = raw.substr(p, e - p);
    c.target = c.arch;
    if (raw.find("sramecc") != std::string::npos) {
        c.sramecc_reported = true;
        c.sramecc = raw.find("sramecc+") != std::string::npos;
        c.target += std::string(":sramecc") + (c.sramecc ? "+" : "-");
    }
    if (raw.find("xnack") != std::string::npos) {
        c.xnack_reported = true;
        c.xnack = raw.find("xnack+") != std::string::npos;
        c.target += std::string(":xnack") + (c.xnack ? "+" : "-");
    }
}

static std::string hip_err(const hipError_t e) {
    const char * n = hipGetErrorName(e);
    return n ? std::string(n) : "hipError " + std::to_string((int) e);
}

int device_visible_count() {
    int n = -1;
    return hipGetDeviceCount(&n) == hipSuccess ? n : -1;
}

DeviceScope::DeviceScope(int d, const char * label, const HipHooks * h) : hooks(h), what(label) {
    const hipError_t ge = hooks ? hooks->get(&prev) : hipGetDevice(&prev);
    if (ge != hipSuccess) { error = what + ": " + hip_err(ge) + " reading the selected device"; return; }
    if (d < -1) { error = what + ": device " + std::to_string(d) + " is not a valid index"; return; }
    dev = d == -1 ? prev : d;
    if (dev == prev) { ok = true; return; }
    const hipError_t se = hooks ? hooks->set(dev) : hipSetDevice(dev);
    if (se != hipSuccess) { error = what + ": " + hip_err(se) + " selecting device " + std::to_string(dev); return; }
    holding = true;
    ok = true;
}

void DeviceScope::restore() {
    if (!holding) return;
    holding = false;
    const hipError_t se = hooks ? hooks->set(prev) : hipSetDevice(prev);
    if (se != hipSuccess) restore_error = what + ": " + hip_err(se) + " restoring device " + std::to_string(prev);
}

DeviceScope::~DeviceScope() { restore(); }   // the fallback for a caller that did not check the restore

// Instruction-level facts are per device arch. Only the arch this engine builds for is characterised here; any other
// device is reported as not characterised, and the guard refuses to load on it rather than guessing.
static void characterise(DeviceCaps & c) {
    if (c.arch == "gfx900") {
        c.matrix = "none";                                   // Vega 10 (MI25): no MFMA, no rocWMMA
        c.dot4 = "absent (emulated via g9_sdot4)";           // no v_dot4_i32_i8 or v_dot2_f32_f16
        c.byte_perm = "v_perm_b32";                          // HIP __byte_perm spills to scratch
        c.shuffle = "ds_bpermute";                           // __shfl_xor lowers to this
    } else if (c.arch == "gfx906") {
        c.matrix = "none";                                   // no MFMA, no rocWMMA
        c.dot4 = "available-with-toolchain-caveat";          // v_dot4_i32_i8 exists; the accumulating v_dot4c does not
        c.byte_perm = "v_perm_b32";                          // HIP __byte_perm spills to scratch
        c.shuffle = "ds_bpermute";                           // __shfl_xor lowers to this
    } else {
        c.matrix = c.dot4 = c.byte_perm = c.shuffle = "not characterised for " + c.arch;
    }
}

static DeviceCaps read_caps(int dev) {
    DeviceCaps c;
    const int n = device_visible_count();
    if (n < 0) { c.error = "hipGetDeviceCount failed: the engine cannot name a device"; return c; }
    if (dev < 0) { c.error = "device " + std::to_string(dev) + " is not a valid index"; return c; }
    if (dev >= n) {
        c.error = "device " + std::to_string(dev) + " is not visible: " + std::to_string(n) + " device(s) are";
        return c;
    }
    hipDeviceProp_t pr;
    const hipError_t pe = hipGetDeviceProperties(&pr, dev);
    if (pe != hipSuccess) { c.error = hip_err(pe) + " reading properties of device " + std::to_string(dev); return c; }
    c.index = dev;
    c.name = pr.name;
    char bus[64] = {0};
    if (hipDeviceGetPCIBusId(bus, sizeof bus, dev) == hipSuccess) {
        c.bdf = bus;
        for (char & ch : c.bdf) ch = (char) tolower((unsigned char) ch);
    }
    c.lanes = pr.warpSize;
    c.units = pr.multiProcessorCount;
    c.clock_mhz = pr.clockRate / 1000;
    c.memory_bytes = pr.totalGlobalMem;
    c.lds_group_kib = (int) (std::max(pr.sharedMemPerBlock, pr.sharedMemPerBlockOptin) / 1024);
    const long long mhz = (long long) pr.memoryClockRate / 1000;   // kHz -> MHz, double data rate on HBM
    if (mhz > 0 && pr.memoryBusWidth > 0)
        c.bandwidth_peak_gibs = (double) mhz * 1e6 * 2.0 * pr.memoryBusWidth / 8.0 / 1073741824.0;
    parse_target(std::string(pr.gcnArchName), c);
    characterise(c);
    return c;
}

DeviceCaps device_caps(int dev) {
    static std::mutex m;
    static std::vector<DeviceCaps> kept;
    int want = dev;
    if (want == -1) {
        const hipError_t ge = hipGetDevice(&want);
        if (ge != hipSuccess) { DeviceCaps c; c.error = hip_err(ge) + ": no device is selected for this thread"; return c; }
    }
    std::lock_guard<std::mutex> lk(m);
    if (want >= 0 && want < (int) kept.size() && kept[want].found()) return kept[want];
    DeviceCaps c = read_caps(want);
    if (c.found()) {   // a failed read is not kept: a driver that answers next time must not be shadowed by it
        if (want >= (int) kept.size()) kept.resize(want + 1);
        kept[want] = c;
    }
    return c;
}

std::string device_caps_line(int dev) {
    const DeviceCaps c = device_caps(dev);
    if (!c.found()) return "device " + std::to_string(dev) + ": no capability record (" + c.error + ")";
    char b[256];
    snprintf(b, sizeof b, "device %d (%s): %s, target %s, %d lanes, %d KiB LDS a group, %d units, %.1f GiB",
             c.index, c.bdf.empty() ? "no bus id" : c.bdf.c_str(), c.arch.c_str(), c.target.c_str(), c.lanes,
             c.lds_group_kib, c.units, c.memory_bytes / 1073741824.0);
    return std::string(b) + ", matrix " + c.matrix;
}

bool device_kernel_compatible(const std::string & arch, int lanes, std::string & why) {
    if (arch != std::string(G9_KERNEL_TARGET)) {
        why = "this build's kernels are compiled for " G9_KERNEL_TARGET "; the device reports " + arch;
        return false;
    }
    if (lanes != kG9KernelLanes) {
        why = "the kernels exchange in " + std::to_string(kG9KernelLanes) + "-lane wavefronts; the device reports " + std::to_string(lanes);
        return false;
    }
    return true;
}

bool kernels_match_device(int dev, std::string & why) {
    const DeviceCaps c = device_caps(dev);
    if (!c.found()) { why = "device " + std::to_string(dev) + " has no capability record: " + (c.error.empty() ? "unknown" : c.error); return false; }
    if (device_kernel_compatible(c.arch, c.lanes, why)) return true;
    why += " (device " + std::to_string(c.index) + (c.bdf.empty() ? "" : ", " + c.bdf) + ")";
    return false;
}

bool kernels_match_device(std::string & why) { return kernels_match_device(-1, why); }

MemBytes make_memory_result(const DeviceScope & sc, const std::string & primary_error, size_t free_b, size_t total_b) {
    MemBytes m;
    m.free_b = free_b;
    m.total_b = total_b;
    if (!primary_error.empty()) m.error = primary_error;
    if (!sc.restore_error.empty()) m.error = m.error.empty() ? sc.restore_error : m.error + "; " + sc.restore_error;
    if (m.error.empty()) return m;
    m.free_b = m.total_b = 0;   // a failed query or a lost device answers nothing about this card
    return m;
}

CopyProbe make_probe_result(const DeviceScope & sc, double gibs_per_s, const std::string & primary_error) {
    CopyProbe p;
    p.dev = sc.dev;
    p.prev = sc.prev;
    p.gibs_per_s = gibs_per_s;
    p.error = primary_error;
    p.restore_error = sc.restore_error;   // a measured rate and a lost caller device are both reported
    return p;
}

MemBytes device_memory(int dev, const HipHooks * hooks) {
    DeviceScope sc(dev, "memory query", hooks);
    if (!sc.ok) { sc.restore(); return make_memory_result(sc, sc.error, 0, 0); }
    size_t f = 0, t = 0;
    const hipError_t e = hipMemGetInfo(&f, &t);
    const std::string primary = e == hipSuccess ? std::string() : hip_err(e) + " reading free memory of device " + std::to_string(sc.dev);
    sc.restore();
    return make_memory_result(sc, primary, e == hipSuccess ? f : 0, e == hipSuccess ? t : 0);
}

CopyProbe device_measure_copy(int dev, size_t mib, const HipHooks * hooks) {
    const int n = device_visible_count();
    if (n < 0) { CopyProbe p; p.error = "hipGetDeviceCount failed: the engine cannot name a device"; return p; }
    int want = dev;
    if (want == -1) {
        const hipError_t ge = hooks ? hooks->get(&want) : hipGetDevice(&want);
        if (ge != hipSuccess) { CopyProbe p; p.error = hip_err(ge) + ": no device is selected for this thread"; return p; }
    }
    if (want < 0) { CopyProbe p; p.error = "device " + std::to_string(want) + " is not a valid index"; return p; }
    if (want >= n) { CopyProbe p; p.error = "device " + std::to_string(want) + " is not visible: " + std::to_string(n) + " device(s) are"; return p; }
    DeviceScope sc(want, "copy probe", hooks);
    if (!sc.ok) { sc.restore(); return make_probe_result(sc, 0, sc.error); }
    const size_t bytes = mib << 20;
    const int rounds = 3;
    void * a = nullptr, * b = nullptr;
    hipEvent_t e0 = nullptr, e1 = nullptr;
    hipError_t e = hipMalloc(&a, bytes);
    if (e == hipSuccess) e = hipMalloc(&b, bytes);
    if (e == hipSuccess) e = hipMemset(a, 0x5a, bytes);
    if (e == hipSuccess) e = hipEventCreate(&e0);
    if (e == hipSuccess) e = hipEventCreate(&e1);
    for (int i = 0; i < 2 && e == hipSuccess; ++i) e = hipMemcpy(b, a, bytes, hipMemcpyDeviceToDevice);   // warm the path
    if (e == hipSuccess) e = hipEventRecord(e0);
    for (int i = 0; i < rounds && e == hipSuccess; ++i) e = hipMemcpy(b, a, bytes, hipMemcpyDeviceToDevice);
    if (e == hipSuccess) e = hipEventRecord(e1);
    if (e == hipSuccess) e = hipEventSynchronize(e1);
    float ms = 0;
    if (e == hipSuccess) e = hipEventElapsedTime(&ms, e0, e1);
    if (e1) (void) hipEventDestroy(e1);
    if (e0) (void) hipEventDestroy(e0);
    if (b) (void) hipFree(b);
    if (a) (void) hipFree(a);
    std::string primary;
    double rate = 0;
    if (e != hipSuccess) primary = hip_err(e) + " measuring the copy rate of device " + std::to_string(want);
    else if (ms <= 0) primary = "the copy probe of device " + std::to_string(want) + " measured no elapsed time";
    else rate = (double) rounds * bytes / (ms / 1000.0) / 1073741824.0;
    sc.restore();   // checked, before the result is assembled: the destructor is only a fallback
    return make_probe_result(sc, rate, primary);
}
} // namespace g9
