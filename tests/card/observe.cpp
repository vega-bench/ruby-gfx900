// observe.so (LD_PRELOAD): counts the GPU kernels a program launches, by name, into the file named by CARD_OBSERVE. It changes no
// argument and no result. The file is mapped memory, so the counts are there however the program ends. Decode steps are captured
// once as hipGraphs and then replayed: a captured kernel counts once a capture, and "(graph launches)" counts the replays.
#include <hip/hip_runtime_api.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cxxabi.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <mutex>
#include <sys/mman.h>
#include <unistd.h>
#include <unordered_map>

namespace {
constexpr int MAX = 2048, GRIDS = 8;
struct Row { char name[184]; std::atomic<uint64_t> count; uint32_t ngrid, more; uint32_t grid[GRIDS][3]; };
static_assert(sizeof(Row) == 296, "card.py reads this layout");
std::mutex mu;
Row * rows() {
    static Row * r = [] {
        const char * p = getenv("CARD_OBSERVE");
        void * m = MAP_FAILED;
        if (p) {
            const int fd = open(p, O_RDWR | O_CREAT, 0644);
            if (fd >= 0 && ftruncate(fd, sizeof(Row) * MAX) == 0) m = mmap(nullptr, sizeof(Row) * MAX, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (fd >= 0) close(fd);
        }
        if (m == MAP_FAILED) { fprintf(stderr, "observe: cannot write CARD_OBSERVE\n"); _exit(97); }
        return (Row *) m;
    }();
    return r;
}
Row * row(const char * name) {   // caller holds mu
    Row * r = rows();
    for (int i = 0; i < MAX; ++i) {
        if (!r[i].name[0]) snprintf(r[i].name, sizeof r[i].name, "%s", name);
        if (!strncmp(r[i].name, name, sizeof r[i].name - 1)) return r + i;
    }
    fprintf(stderr, "observe: more than %d kernels\n", MAX); _exit(97);
}
template <class F> F next(const char * n) {
    F f = (F) dlsym(RTLD_NEXT, n);
    if (!f) { fprintf(stderr, "observe: %s not found\n", n); _exit(97); }
    return f;
}
void note(const void * fn, hipStream_t s, dim3 g) {
    static const auto name_of = next<const char * (*)(const void *, hipStream_t)>("hipKernelNameRefByPtr");
    static std::unordered_map<const void *, Row *> seen;
    std::lock_guard<std::mutex> l(mu);
    Row *& r = seen[fn];
    if (!r) {
        const char * n = name_of(fn, s);
        int bad = 0;
        char * d = n ? abi::__cxa_demangle(n, nullptr, nullptr, &bad) : nullptr;
        r = row(d ? d : n ? n : "(no name)");
        free(d);
    }
    r->count.fetch_add(1, std::memory_order_relaxed);
    for (uint32_t i = 0; i < r->ngrid; ++i) if (r->grid[i][0] == g.x && r->grid[i][1] == g.y && r->grid[i][2] == g.z) return;
    if (r->ngrid == GRIDS) { r->more = 1; return; }
    r->grid[r->ngrid][0] = g.x; r->grid[r->ngrid][1] = g.y; r->grid[r->ngrid][2] = g.z; ++r->ngrid;
}
} // namespace

#define LAUNCH(NAME) \
extern "C" hipError_t NAME(const void * fn, dim3 g, dim3 b, void ** a, size_t sh, hipStream_t s) { \
    static const auto f = next<hipError_t (*)(const void *, dim3, dim3, void **, size_t, hipStream_t)>(#NAME); \
    const hipError_t rc = f(fn, g, b, a, sh, s); \
    if (rc == hipSuccess) note(fn, s, g); \
    return rc; \
}
#undef hipLaunchKernel
#undef hipLaunchKernel_spt
#undef hipGraphLaunch
LAUNCH(hipLaunchKernel)
LAUNCH(hipLaunchKernel_spt)
extern "C" hipError_t hipGraphLaunch(hipGraphExec_t g, hipStream_t s) {
    static const auto f = next<hipError_t (*)(hipGraphExec_t, hipStream_t)>("hipGraphLaunch");
    const hipError_t rc = f(g, s);
    if (rc == hipSuccess) { std::lock_guard<std::mutex> l(mu); static Row * r = row("(graph launches)"); r->count.fetch_add(1, std::memory_order_relaxed); }
    return rc;
}
