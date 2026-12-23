// GPU helpers shared by host code: error checks, device buffers, streams.
#pragma once
#include <algorithm>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>

#define G9_CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "HIP error %s at %s:%d: %s\n", hipGetErrorString(e_), __FILE__, __LINE__, #x); abort(); } } while (0)

// ROCm sends a host-device copy over 16 KB through the SDMA engine, which stalls a busy stream ~2 ms (the PLE rows of a
// step with 3+ columns): copies up to 64 KB run as shader blits instead. Set before the first HIP call (ROCclr reads it
// when the runtime starts), in every program that includes this header; a value the user set wins.
inline const bool g9_blit_copy_default = (setenv("GPU_FORCE_BLIT_COPY_SIZE", "64", 0), true);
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

size_t device_free_bytes();
size_t device_total_bytes();

} // namespace g9
