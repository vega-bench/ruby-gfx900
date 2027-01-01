// GPU helpers shared by host code: error checks, device buffers, streams.
#pragma once
#include <algorithm>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>

#define G9_CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "HIP error %s at %s:%d: %s\n", hipGetErrorString(e_), __FILE__, __LINE__, #x); abort(); } } while (0)

// ROCm sends a host-device copy over 16 KB through the SDMA engine, which stalls a busy stream ~2 ms (the PLE rows of a
// step with 3+ columns): copies up to 64 KB run as shader blits instead. Set before the first HIP call (ROCclr reads it
// when the runtime starts), in every program that includes this header; a value the user set wins.
inline const bool g9_blit_copy_default = (setenv("GPU_FORCE_BLIT_COPY_SIZE", "64", 0), true);
// Poll for up to 2 ms before sleeping when waiting for a finished GPU step; reduces wake latency at the cost of one busy CPU
// core while replies are written. Read when the runtime starts; ROC_ACTIVE_WAIT_TIMEOUT=0 turns it off.
inline const bool g9_active_wait_default = (setenv("ROC_ACTIVE_WAIT_TIMEOUT", "2000", 0), true);
// The runtime's host memory (queues, signals, hipHostMalloc) as driver memory, not as pages of this process: when Linux moves
// or swaps such a page (another program reads large files), the driver stops all GPU queues of the process until it is
// mapped again, 10 ms to seconds each (/sys/class/kfd/kfd/proc/*/stats_*/evicted_ms). Read when the runtime starts.
// That memory comes from one pool for all cards and programs (Linux: half of the RAM). Bytes left in it, or -1 if unknown:
inline long long g9_pinned_room() {
    long long tot = -1, used = 0;
    for (int i = 0; i < 64; ++i)
        for (int k = 0; k < 2; ++k) {
            const std::string p = "/sys/class/drm/card" + std::to_string(i) + "/device/mem_info_gtt_" + (k ? "used" : "total");
            if (FILE * f = fopen(p.c_str(), "r")) { long long v = 0; if (fscanf(f, "%lld", &v) == 1) { if (k) used += v; else tot = std::max(tot, v); } fclose(f); }
        }
    return tot < 0 ? -1 : std::max(0ll, tot - used);
}
constexpr long long G9_PINNED_SPARE = 1536ll << 20;   // left in the pool for the runtime and the small buffers
// Linux lists the mapped filename behind the .so.1 symlink. Match the ROCr
// 1.18 family by basename, including an unlinked library still in use.
inline bool g9_legacy_rocr_mapping(std::string_view line) {
    // Ignore data-only mappings of old libraries, e.g. a file being inspected.
    const auto end = line.find(' ');
    if (end == std::string_view::npos) return false;
    const auto perm = line.find_first_not_of(' ', end);
    if (perm == std::string_view::npos || line.size() - perm < 5 ||
        line[perm + 2] != 'x' || line[perm + 4] != ' ') return false;
    const auto slash = line.rfind('/');
    if (slash == std::string_view::npos) return false;
    line.remove_prefix(slash + 1);
    if (!line.empty() && line.back() == '\n') line.remove_suffix(1);
    constexpr std::string_view deleted = " (deleted)";
    if (line.size() >= deleted.size() && line.substr(line.size() - deleted.size()) == deleted)
        line.remove_suffix(deleted.size());
    constexpr std::string_view name = "libhsa-runtime64.so.1.18";
    if (line.substr(0, name.size()) != name) return false;
    line.remove_prefix(name.size());
    if (line.empty()) return true;
    return line.size() > 1 && line.front() == '.' &&
           line.find_first_not_of("0123456789", 1) == std::string_view::npos;
}

// If ROCr is loaded later or has another name, use the pair. Older thunks
// that lack the SVM control ignore it.
inline bool g9_legacy_gtt() {
    FILE * f = fopen("/proc/self/maps", "r");
    if (!f) return false;
    char line[4096];
    bool legacy = false;
    while (fgets(line, sizeof line, f))
        if (g9_legacy_rocr_mapping(line)) { legacy = true; break; }
    fclose(f);
    return legacy;
}

inline const bool g9_userptr_default = [] {
    const char * u = getenv("HSA_USERPTR_FOR_PAGED_MEM");
    if (u && std::strcmp(u, "0")) return true;
    if (!u) {
        const long long r = g9_pinned_room();
        if (r >= 0 && r < G9_PINNED_SPARE) return true;
    }
    // ROCr 1.22 otherwise backs the AQL pointer page with SVM, without the BO KFD requires.
    // Disable that fallback first. With an explicit SVM opt-in, leave USERPTR to the caller.
    if (!g9_legacy_gtt()) {
        const char * s = getenv("HSA_SVM_FOR_PAGED_MEM");
        if (s && std::strcmp(s, "0")) return true;
        if (setenv("HSA_SVM_FOR_PAGED_MEM", "0", 0)) return true;
    }
    setenv("HSA_USERPTR_FOR_PAGED_MEM", "0", 0);
    return true;
}();

namespace g9 {

[[noreturn]] void out_of_vram(size_t bytes);   // a readable message (sizes, what to try) and exit(2)

// one device allocation; move-only
struct DevBuf {
    void * p = nullptr;
    size_t n = 0;
    DevBuf() = default;
    explicit DevBuf(size_t bytes) { alloc(bytes); }
    ~DevBuf() { release(); }
    DevBuf(const DevBuf &) = delete;
    DevBuf & operator=(const DevBuf &) = delete;
    DevBuf(DevBuf && o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
    DevBuf & operator=(DevBuf && o) noexcept { release(); p = o.p; n = o.n; o.p = nullptr; o.n = 0; return *this; }
    void alloc(size_t bytes) {
        release();
        if (bytes) { hipError_t e = hipMalloc(&p, bytes); if (e == hipErrorOutOfMemory) out_of_vram(bytes); G9_CK(e); }
        n = bytes;
    }
    void release() { if (p) (void) hipFree(p); p = nullptr; n = 0; }
    template <class T> T * as() const { return (T *) p; }
};

// Device capability record: the single place that says what this engine can execute on the device it runs on. Readers:
// the weight guard in model.cpp, the fit planner in fit.cpp and tools/g9-device. It never branches on a model
// architecture name, and the instruction-level fields are filled only for a device arch this engine characterises. A
// record that could not be read carries the reason: an upload or a fit plan fails rather than assuming compatibility.
#ifndef G9_KERNEL_TARGET
#define G9_KERNEL_TARGET "gfx906"   // CMake sets this from CMAKE_HIP_ARCHITECTURES; the fallback is the same value
#endif
constexpr int kG9KernelLanes = 64;   // the wavefront width the v4 layout and the kernel exchanges assume

struct DeviceCaps {
    int index = -1;                     // the device described; -1 when the record is unavailable
    std::string error;                  // why it is unavailable; empty when it is
    std::string name;                   // as the driver reports it
    std::string bdf;                    // PCI bus id, lower case, as the driver reports it
    std::string arch;                   // "gfx906"
    std::string target;                 // the arch plus the feature modes the driver stated, e.g. "gfx906:sramecc+:xnack-"
    bool sramecc_reported = false, xnack_reported = false;   // a mode the driver did not state is unknown, not off
    bool sramecc = false, xnack = false;
    int lanes = 0;                      // wavefront width
    int lds_group_kib = 0;              // shared memory one workgroup may take
    int units = 0;                      // compute units
    long long clock_mhz = 0;
    size_t memory_bytes = 0;            // total on the card, as the driver reports it
    double bandwidth_peak_gibs = 0;     // from the reported memory clock and bus width; 0 when not reported
    double bandwidth_measured_gibs = 0; // unset until a read-bandwidth probe measures it (ticket 9)
    std::string matrix = "none";        // matrix/tensor instructions: none on gfx906 (no MFMA, no rocWMMA)
    std::string dot4 = "absent";        // v_dot4_i32_i8: available, with the toolchain-emission caveat on gfx906
    std::string byte_perm;              // v_perm_b32 on gfx906 (HIP __byte_perm spills to scratch)
    std::string shuffle;                // ds_bpermute, what __shfl_xor lowers to
    bool found() const { return index >= 0; }
};

// The two HIP entry points a device scope needs. Injecting them lets the restore path be tested with a failure that
// cannot be produced on healthy hardware; production passes no hooks and uses the real calls.
struct HipHooks {
    std::function<hipError_t(int *)> get;
    std::function<hipError_t(int)> set;
};

// Selects one device so the calls in its scope run there, then restores the caller's device. ok is false unless the
// device named was selected, so a failed selection never leaves another card's answers in the result. Call restore()
// before reading restore_error: the destructor only calls it as a fallback.
struct DeviceScope {
    int dev = -1, prev = -1;
    bool ok = false, holding = false;
    const HipHooks * hooks = nullptr;
    std::string what, error, restore_error;
    DeviceScope(int dev, const char * what, const HipHooks * hooks = nullptr);   // NOLINT: one-argument on purpose
    void restore();                              // checked; sets restore_error when the caller's device cannot be put back
    ~DeviceScope();
    DeviceScope(const DeviceScope &) = delete;
    DeviceScope & operator=(const DeviceScope &) = delete;
};

int device_visible_count();                   // HIP device count, -1 when the driver cannot be asked
DeviceCaps device_caps(int dev = -1);         // by value; a failed read is retried and never kept as authority
std::string device_caps_line(int dev = -1);   // one line describing one device
bool device_kernel_compatible(const std::string & arch, int lanes, std::string & why);   // the rule on its own
bool kernels_match_device(int dev, std::string & why);   // false when the record is unavailable as well as unfit
bool kernels_match_device(std::string & why);            // on the device this thread is on

struct MemBytes { size_t free_b = 0, total_b = 0; std::string error; };
MemBytes device_memory(int dev, const HipHooks * hooks = nullptr);   // live on the named device (-1: this thread's)

struct CopyProbe {
    double gibs_per_s = 0;                    // device-to-device copy: every byte is read and written
    int dev = -1, prev = -1;
    std::string error, restore_error;
};
CopyProbe device_measure_copy(int dev, size_t mib, const HipHooks * hooks = nullptr);   // probes dev, then restores the caller's device
// the two result shapes, assembled after the scope has restored: a primary failure and a lost device are kept apart
MemBytes make_memory_result(const DeviceScope & sc, const std::string & primary_error, size_t free_b, size_t total_b);
CopyProbe make_probe_result(const DeviceScope & sc, double gibs_per_s, const std::string & primary_error);

size_t device_free_bytes();
size_t device_total_bytes();

// G9_VRAM_AUDIT=1: lightweight per-device hipMemGetInfo delta telemetry (zero overhead when off).
bool vram_audit_enabled();
void vram_audit_mark(const char * tag, int dev = -1);
void vram_audit_reset(int dev = -1);

struct VramAuditScope {
    const char * tag;
    int dev;
    explicit VramAuditScope(const char * label, int device = -1) : tag(label), dev(device) {
        if (vram_audit_enabled()) vram_audit_mark(tag, dev);
    }
    ~VramAuditScope() {
        if (vram_audit_enabled()) vram_audit_mark(tag, dev);
    }
    VramAuditScope(const VramAuditScope &) = delete;
    VramAuditScope & operator=(const VramAuditScope &) = delete;
};

// True iff two distinct cards have bidirectional peer access (and G9_RS_P2P != 0).
// Direct cross-GPU copies (hipMemcpyPeerAsync / hipMemcpyDefault) fault on ROCm when
// only one card can reach the other's VRAM (e.g. asymmetric BAR size), so require both
// directions before allowing direct copies; otherwise callers stage through pinned host RAM.
inline bool can_p2p(int dev_a, int dev_b) {
    if (dev_a < 0 || dev_b < 0 || dev_a == dev_b) return false;
    const char * e = getenv("G9_RS_P2P");
    if (e && *e && atoi(e) <= 0) return false;
    int can0 = 0, can1 = 0;
    if (hipDeviceCanAccessPeer(&can0, dev_a, dev_b) != hipSuccess || !can0) { (void) hipGetLastError(); return false; }
    if (hipDeviceCanAccessPeer(&can1, dev_b, dev_a) != hipSuccess || !can1) { (void) hipGetLastError(); return false; }
    int prev = -1;
    (void) hipGetDevice(&prev);
    bool ok = true;
    const int d[2] = {dev_a, dev_b};
    for (int i = 0; i < 2; ++i) {
        if (hipSetDevice(d[i]) != hipSuccess) { (void) hipGetLastError(); ok = false; break; }
        const hipError_t err = hipDeviceEnablePeerAccess(d[i ^ 1], 0);
        (void) hipGetLastError();
        if (err != hipSuccess && err != hipErrorPeerAccessAlreadyEnabled) { ok = false; break; }
    }
    if (prev >= 0) (void) hipSetDevice(prev);
    return ok;
}

} // namespace g9
