// Cooperative grid-barrier residency helpers for Qwen4 fused kernels.
// A kernel whose blocks spin on a grid-wide barrier deadlocks if launched with more blocks than
// can be resident concurrently on the card (e.g. 64-block k_ffm/k_ffn/k_hcx on 56-CU MI25s).
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#ifndef COOP_GRID_NO_HOST
#include <hip/hip_runtime.h>
#include <mutex>
#include <unordered_map>
#endif

namespace g9 {

// Compute the row-split k_ffn grid size from the minimum concurrently resident blocks across
// both cards (`min_res`), the compile-time ceiling (`max_g`, 64), and an optional G9_RS_G override.
// Returns 0 if `min_res <= 0`. If `req > 0`, clamps `req` to [1, min(max_g, min_res)] and sets
// `clamped = true` if `req` exceeded the available resident ceiling.
inline int coop_rs_grid(int min_res, int max_g, int req, bool * clamped = nullptr) {
    if (clamped) *clamped = false;
    if (min_res <= 0 || max_g <= 0) return 0;
    const int avail = std::min(min_res, max_g);
    if (req > 0) {
        if (req > avail) {
            if (clamped) *clamped = true;
            return avail;
        }
        return req;
    }
    return avail;
}

// Whether `k_ffn` launched with `grid` blocks fits `nt` columns inside `mr` rounds/block.
// `fcol`: routed down cut by columns (32 row groups) vs rows (16 row groups).
inline bool coop_ffn_fits_mr(int grid, int nt, bool fcol, int mr) {
    if (grid <= 0 || nt <= 0 || mr <= 0) return false;
    const int gu_items = nt * 9 * 4;              // (8 routed + 1 shared) * (512 / 128) row groups
    const int dn_items = nt * (fcol ? 32 : 16);   // 2048 / 64 or 2048 / 128 row groups
    return (gu_items + grid - 1) / grid <= mr && (dn_items + grid - 1) / grid <= mr;
}

// Cooperative mixer launch plan for `nt > 1` columns given per-rank residency booleans.
// Under `split_cs` (G9_HC_CS), both ranks MUST agree on whether to run fused (`ok`) and
// whether to run `k_hcx` (`use_x`), or the two ranks' HcCs swap layouts would diverge.
struct CoopHcPlan {
    bool use_x = false;   // both ranks launch k_hcx (64 blocks)
    bool ok    = false;   // fused mixer (k_hcx / k_hcw / k_hcfn) is safe on all participating ranks
    bool w[2]  = {};      // per-rank: prefer k_hcw over k_hcfn when !use_x
};

inline CoopHcPlan coop_hc_plan(int nt, bool split_cs, bool x_ok, bool w0, bool fn0, bool w1, bool fn1) {
    CoopHcPlan p{};
    if (split_cs && nt > 8 && x_ok) {
        p.use_x = true;
        p.ok = true;
        return p;
    }
    if (split_cs) {
        // k_hcfn / k_hcw column split supports at most 16 columns total (8 + 8)
        if (nt <= 16 && (w0 || fn0) && (w1 || fn1)) {
            p.ok = true;
            p.w[0] = w0;
            p.w[1] = w1;
        }
        return p;
    }
    if (w0 || fn0) {
        p.ok = true;
        p.w[0] = w0;
        p.w[1] = w0;
    }
    return p;
}

#ifndef COOP_GRID_NO_HOST

// Compute-unit count of device `dev`, optionally capped by G9_CU_CAP for testing smaller-CU GPUs.
inline int coop_dev_cu(int dev) {
    static const int cap = getenv("G9_CU_CAP") ? atoi(getenv("G9_CU_CAP")) : 0;
    int cu = 0;
    if (hipDeviceGetAttribute(&cu, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess || cu <= 0) return 0;
    if (cap > 0 && cap < cu) cu = cap;
    return cu;
}

// Maximum concurrently resident blocks of `kern` (`block_size` threads, 0 dynamic LDS) on `dev`.
// Cached per (dev, kern, block_size); safe to call concurrently from rank 0 / rank 1 threads.
// Pre-warmed at model load (Qwen35::q4_coop_warmup) so forward passes and HIP graph captures
// hit the cache without issuing HIP runtime queries or hipSetDevice().
inline int coop_max_resident(int dev, const void * kern, int block_size) {
    if (!kern || dev < 0 || block_size <= 0) return 0;
    struct Key {
        int dev; const void * kern; int bs;
        bool operator==(const Key & o) const { return dev == o.dev && kern == o.kern && bs == o.bs; }
    };
    struct Hash {
        size_t operator()(const Key & k) const {
            return std::hash<const void *>{}(k.kern) ^ ((size_t) k.dev << 1) ^ ((size_t) k.bs << 8);
        }
    };
    static std::mutex mu;
    static std::unordered_map<Key, int, Hash> cache;
    const Key key{dev, kern, block_size};
    {
        std::lock_guard<std::mutex> lk(mu);
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;
    }
    int prev = -1;
    (void) hipGetDevice(&prev);
    if (prev != dev && hipSetDevice(dev) != hipSuccess) return 0;
    int per_cu = 0;
    const hipError_t err = hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu, kern, block_size, 0);
    const int cu = coop_dev_cu(dev);
    if (prev >= 0 && prev != dev) (void) hipSetDevice(prev);
    const int res = (err == hipSuccess && per_cu > 0 && cu > 0) ? per_cu * cu : 0;
    std::lock_guard<std::mutex> lk(mu);
    cache[key] = res;
    return res;
}

#endif // COOP_GRID_NO_HOST

} // namespace g9
