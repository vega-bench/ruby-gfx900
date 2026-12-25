// moe_pcie_bench: dual-card PCIe 3.0 + HBM2 MoE expert-streaming microbenchmark for gfx900 (MI25 / WX 9100).
// Measures sustained bandwidth and per-expert latency for reading random expert-sized blocks (256 KiB .. 4 MiB)
// from a large pinned host DDR4 pool (default 512 MiB/card, beating CPU L3) vs HBM2:
//   - hbm2         : GPU streaming uint4 read from HBM2 (ceiling baseline)
//   - zc-noncoh    : GPU shader zero-copy read from hipHostMallocNonCoherent pinned DDR4 (HIP-graph compatible)
//   - zc-coh       : GPU shader zero-copy read from hipHostMallocCoherent pinned DDR4 (uncached over PCIe)
//   - sdma-copy    : hipMemcpyAsync H2D into HBM2 staging (K random expert copies/step)
//   - sdma+read-1s : hipMemcpyAsync + HBM2 read on ONE stream (exposes ROCm SDMA/compute switch stall)
//   - sdma+read-2s : 2-stream double-buffered SDMA copy overlapped with HBM2 read (copy stream + compute stream)
// Runs both 1-card (dev 0 solo) and 2-card (dev 0 + dev 1 concurrent) when >= 2 GPUs are visible, verifies a
// modular 32-bit sum over every word read (no DCE), and prints calibrated NemoChonk-Nano-95B-A7B-Preview tok/s
// projections at the end.
//
//   build:  hipcc -O3 --offload-arch=gfx900 tools/moe_pcie_bench.hip -o moe_pcie_bench
//   run:    ./moe_pcie_bench [POOL_MB=512] [REPS=9] [ITERS=8]
//
// Inside the ROCm 6.3.4 build container (from repo root):
//   hipcc -O3 --offload-arch=gfx900 tools/moe_pcie_bench.hip -o build/moe_pcie_bench && ./build/moe_pcie_bench

#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x) do { \
    hipError_t e_ = (x); \
    if (e_ != hipSuccess) { \
        fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); \
        exit(1); \
    } \
} while (0)

constexpr int MAX_K = 16;
constexpr int READ_BLOCKS = 64;     // 64 CUs on Vega 10 (MI25 / WX 9100)
constexpr int READ_THREADS = 256;   // 4 wave64/block

struct PtrList {
    const uint4 * p[MAX_K];
};

static inline uint32_t slot_tag(uint32_t slot_id) {
    return (slot_id + 1u) * 0x9e3779b9u;
}

static inline uint32_t expected_sum(uint32_t slot_id, uint32_t n_words) {
    const uint64_t n = n_words;
    const uint32_t tri = (uint32_t) ((n * (n - 1ULL)) / 2ULL);
    return n_words * slot_tag(slot_id) + 2654435761u * tri;
}

// Fill one contiguous buffer of `n_slots` slots, each `slot_bytes` bytes (multiple of 16).
static void fill_pool(uint32_t * base, size_t n_slots, size_t slot_bytes) {
    const uint32_t n_words = (uint32_t) (slot_bytes / 4);
    for (size_t s = 0; s < n_slots; ++s) {
        uint32_t * p = base + s * n_words;
        const uint32_t tag = slot_tag((uint32_t) s);
        for (uint32_t j = 0; j < n_words; ++j) {
            p[j] = tag + j * 2654435761u;
        }
    }
}

// Single-expert streaming uint4 reader (used for SDMA-staged HBM2 reads).
__global__ void __launch_bounds__(READ_THREADS)
k_read_one(const uint4 * __restrict__ src, uint32_t n_vec4, uint32_t * __restrict__ out) {
    __shared__ uint32_t sh[READ_THREADS];
    uint32_t acc = 0;
    const uint32_t stride = gridDim.x * READ_THREADS;
    for (uint32_t i = blockIdx.x * READ_THREADS + threadIdx.x; i < n_vec4; i += stride) {
        const uint4 v = src[i];
        acc += v.x + v.y + v.z + v.w;
    }
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int off = READ_THREADS / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) sh[threadIdx.x] += sh[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(out, sh[0]);
}

// Multi-expert batched streaming uint4 reader: reads K experts in one launch (grid.y = K).
// Works identically on HBM2 pointers and mapped pinned host pointers (zero-copy).
__global__ void __launch_bounds__(READ_THREADS)
k_read_batch(PtrList pl, uint32_t n_vec4, uint32_t * __restrict__ out) {
    __shared__ uint32_t sh[READ_THREADS];
    const uint32_t e = blockIdx.y;
    const uint4 * __restrict__ src = pl.p[e];
    uint32_t acc = 0;
    const uint32_t stride = gridDim.x * READ_THREADS;
    for (uint32_t i = blockIdx.x * READ_THREADS + threadIdx.x; i < n_vec4; i += stride) {
        const uint4 v = src[i];
        acc += v.x + v.y + v.z + v.w;
    }
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int off = READ_THREADS / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) sh[threadIdx.x] += sh[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(out + e, sh[0]);
}

static void print_gtt_info() {
    long long tot = -1, used = 0;
    for (int i = 0; i < 64; ++i) {
        for (int k = 0; k < 2; ++k) {
            const std::string p = "/sys/class/drm/card" + std::to_string(i) +
                                  "/device/mem_info_gtt_" + (k ? "used" : "total");
            if (FILE * f = fopen(p.c_str(), "r")) {
                long long v = 0;
                if (fscanf(f, "%lld", &v) == 1) {
                    if (k) used += v;
                    else tot = std::max(tot, v);
                }
                fclose(f);
            }
        }
    }
    if (tot > 0) {
        printf("host GTT pool: %.2f GiB used / %.2f GiB total (%.2f GiB free)\n",
               used / (double)(1ULL << 30), tot / (double)(1ULL << 30),
               std::max(0LL, tot - used) / (double)(1ULL << 30));
    }
}

struct BenchStats {
    double med_us = 0.0;      // median wall time per step (K experts across active cards)
    double bw_agg_gbs = 0.0;  // aggregate GB/s across active cards (1e9 B/s)
    double bw_card_gbs = 0.0; // per-card GB/s
    double us_per_exp = 0.0;  // us per expert per card
    int bad = 0;
};

static double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char ** argv) {
    const size_t pool_mb = argc > 1 ? (size_t) atoi(argv[1]) : 512;
    const int reps = argc > 2 ? atoi(argv[2]) : 9;
    const int iters = argc > 3 ? atoi(argv[3]) : 8;
    const size_t pool_bytes = pool_mb * (1ULL << 20);
    const size_t max_exp_bytes = 4ULL << 20;   // 4 MiB max block size
    const size_t hbm_pool_bytes = 64ULL << 20; // 64 MiB HBM2 pool per card (beats 4 MiB L2)

    int nd_avail = 0;
    CK(hipGetDeviceCount(&nd_avail));
    if (nd_avail < 1) {
        fprintf(stderr, "no HIP devices found\n");
        return 1;
    }
    const int max_cards = std::min(nd_avail, 2);
    for (int d = 0; d < max_cards; ++d) {
        hipDeviceProp_t p;
        CK(hipGetDeviceProperties(&p, d));
        char bus[32];
        CK(hipDeviceGetPCIBusId(bus, sizeof bus, d));
        printf("dev %d: %s | %s | %d CUs | PCI %s | %.2f GiB HBM\n",
               d, p.name, p.gcnArchName, p.multiProcessorCount, bus,
               p.totalGlobalMem / (double)(1ULL << 30));
    }
    print_gtt_info();
    printf("config: host pool = %zu MiB/card (x2 modes), HBM pool = %zu MiB/card, reps = %d, iters = %d\n\n",
           pool_mb, hbm_pool_bytes >> 20, reps, iters);

    // Allocate pinned host pools (non-coherent and coherent) and HBM2 pools per card.
    void * h_noncoh[2] = {};
    void * h_coh[2] = {};
    void * d_hbm[2] = {};
    void * d_stage[2][2] = {};
    uint32_t * d_out[2] = {};
    hipStream_t st_comp[2] = {};
    hipStream_t st_copy[2] = {};
    hipEvent_t ev_copy[2][2] = {};
    hipEvent_t ev_comp[2][2] = {};

    unsigned flags_noncoh = hipHostMallocMapped | hipHostMallocPortable;
#ifdef hipHostMallocNonCoherent
    flags_noncoh |= hipHostMallocNonCoherent;
    const char * noncoh_label = "Mapped|Portable|NonCoherent";
#else
    const char * noncoh_label = "Mapped|Portable (default)";
#endif
    const unsigned flags_coh = hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent;
    printf("pinned flags: zc-noncoh = %s | zc-coh = Mapped|Portable|Coherent\n", noncoh_label);

    for (int r = 0; r < max_cards; ++r) {
        CK(hipSetDevice(r));
        CK(hipHostMalloc(&h_noncoh[r], pool_bytes, flags_noncoh));
        CK(hipHostMalloc(&h_coh[r], pool_bytes, flags_coh));
        CK(hipMalloc(&d_hbm[r], hbm_pool_bytes));
        CK(hipMalloc(&d_stage[r][0], max_exp_bytes));
        CK(hipMalloc(&d_stage[r][1], max_exp_bytes));
        CK(hipMalloc(&d_out[r], MAX_K * sizeof(uint32_t)));
        CK(hipStreamCreateWithFlags(&st_comp[r], hipStreamNonBlocking));
        CK(hipStreamCreateWithFlags(&st_copy[r], hipStreamNonBlocking));
        for (int s = 0; s < 2; ++s) {
            CK(hipEventCreateWithFlags(&ev_copy[r][s], hipEventDisableTiming));
            CK(hipEventCreateWithFlags(&ev_comp[r][s], hipEventDisableTiming));
        }
    }

    // Device pointers for mapped host memory (UVA returns same pointer on ROCm, use hipHostGetDevicePointer to be explicit).
    const uint8_t * dev_noncoh[2] = {};
    const uint8_t * dev_coh[2] = {};
    for (int r = 0; r < max_cards; ++r) {
        CK(hipSetDevice(r));
        void * dp0 = nullptr, * dp1 = nullptr;
        CK(hipHostGetDevicePointer(&dp0, h_noncoh[r], 0));
        CK(hipHostGetDevicePointer(&dp1, h_coh[r], 0));
        dev_noncoh[r] = (const uint8_t *) dp0;
        dev_coh[r] = (const uint8_t *) dp1;
    }

    // Sizes matching NemoChonk-Nano-95B-A7B-Preview experts:
    //   900 KiB = ~1 half-expert per card under G9_RSPLIT=0,1 (1.8 MB full expert)
    //   1800 KiB = 1 full expert on 1 card; 4096 KiB = multi-expert / prefill chunk
    const std::vector<size_t> exp_sizes = {256ULL << 10, 512ULL << 10, 900ULL * 1024ULL, 1800ULL * 1024ULL, 4096ULL << 10};
    const std::vector<int> ks_for_900k = {1, 3, 5, 10};

    // Save dual-card 900 KiB K=5 metrics for NemoChonk projection table at the end.
    double proj_hbm_gbs = 0.0, proj_sdma_gbs = 0.0, proj_sdma2_gbs = 0.0, proj_zc_noncoh_gbs = 0.0, proj_zc_coh_gbs = 0.0;
    double proj_prefill_sdma_gbs = 0.0;
    int total_bad = 0;

    auto run_case = [&](int n_cards, size_t exp_bytes, int K, const char * mode) -> BenchStats {
        BenchStats st{};
        const size_t n_slots_host = pool_bytes / exp_bytes;
        const size_t n_slots_hbm = hbm_pool_bytes / exp_bytes;
        const uint32_t n_words = (uint32_t) (exp_bytes / 4);
        const uint32_t n_vec4 = (uint32_t) (exp_bytes / 16);

        // Build deterministic non-repeating pseudo-random slot schedules for every iteration (defeats CPU L3 / GPU L2).
        std::vector<std::vector<uint32_t>> sched(n_cards * iters, std::vector<uint32_t>(K));
        uint64_t rng = 0x123456789abcdef0ULL ^ (exp_bytes * 1315423911ULL) ^ ((uint64_t) K << 24);
        const bool is_hbm = strcmp(mode, "hbm2") == 0;
        const size_t n_slots = is_hbm ? n_slots_hbm : n_slots_host;
        for (int r = 0; r < n_cards; ++r) {
            for (int it = 0; it < iters; ++it) {
                for (int k = 0; k < K; ++k) {
                    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                    sched[r * iters + it][k] = (uint32_t) ((rng * 2685821657736338717ULL) % n_slots);
                }
            }
        }

        // Precompute expected checksums for the last iteration (verified after every rep).
        std::vector<uint32_t> exp_chk[2];
        for (int r = 0; r < n_cards; ++r) {
            exp_chk[r].resize(K);
            for (int k = 0; k < K; ++k) exp_chk[r][k] = expected_sum(sched[r * iters + (iters - 1)][k], n_words);
        }

        auto exec_one_iter = [&](int it, int step_base, bool verify_last) {
            if (is_hbm || strcmp(mode, "zc-noncoh") == 0 || strcmp(mode, "zc-coh") == 0) {
                for (int r = 0; r < n_cards; ++r) {
                    CK(hipSetDevice(r));
                    if (verify_last) CK(hipMemsetAsync(d_out[r], 0, K * sizeof(uint32_t), st_comp[r]));
                    PtrList pl{};
                    const uint8_t * base = is_hbm ? (const uint8_t *) d_hbm[r]
                                                  : (strcmp(mode, "zc-noncoh") == 0 ? dev_noncoh[r] : dev_coh[r]);
                    for (int k = 0; k < K; ++k) {
                        pl.p[k] = (const uint4 *) (base + (size_t) sched[r * iters + it][k] * exp_bytes);
                    }
                    k_read_batch<<<dim3(READ_BLOCKS, K), READ_THREADS, 0, st_comp[r]>>>(pl, n_vec4, d_out[r]);
                }
            } else if (strcmp(mode, "sdma-copy") == 0) {
                for (int r = 0; r < n_cards; ++r) {
                    CK(hipSetDevice(r));
                    const uint8_t * hbase = (const uint8_t *) h_noncoh[r];
                    for (int k = 0; k < K; ++k) {
                        const uint8_t * src = hbase + (size_t) sched[r * iters + it][k] * exp_bytes;
                        CK(hipMemcpyAsync(d_stage[r][(step_base + k) & 1], src, exp_bytes, hipMemcpyHostToDevice, st_copy[r]));
                    }
                }
            } else if (strcmp(mode, "sdma+read-1s") == 0) {
                for (int r = 0; r < n_cards; ++r) {
                    CK(hipSetDevice(r));
                    if (verify_last) CK(hipMemsetAsync(d_out[r], 0, K * sizeof(uint32_t), st_comp[r]));
                    const uint8_t * hbase = (const uint8_t *) h_noncoh[r];
                    for (int k = 0; k < K; ++k) {
                        const uint8_t * src = hbase + (size_t) sched[r * iters + it][k] * exp_bytes;
                        CK(hipMemcpyAsync(d_stage[r][0], src, exp_bytes, hipMemcpyHostToDevice, st_comp[r]));
                        k_read_one<<<READ_BLOCKS, READ_THREADS, 0, st_comp[r]>>>(
                            (const uint4 *) d_stage[r][0], n_vec4, d_out[r] + k);
                    }
                }
            } else if (strcmp(mode, "sdma+read-2s") == 0) {
                for (int r = 0; r < n_cards; ++r) {
                    CK(hipSetDevice(r));
                    if (verify_last) CK(hipMemsetAsync(d_out[r], 0, K * sizeof(uint32_t), st_comp[r]));
                    const uint8_t * hbase = (const uint8_t *) h_noncoh[r];
                    for (int k = 0; k < K; ++k) {
                        const int step = step_base + k;
                        const int sl = step & 1;
                        if (step >= 2) CK(hipStreamWaitEvent(st_copy[r], ev_comp[r][sl], 0));
                        const uint8_t * src = hbase + (size_t) sched[r * iters + it][k] * exp_bytes;
                        CK(hipMemcpyAsync(d_stage[r][sl], src, exp_bytes, hipMemcpyHostToDevice, st_copy[r]));
                        CK(hipEventRecord(ev_copy[r][sl], st_copy[r]));
                        CK(hipStreamWaitEvent(st_comp[r], ev_copy[r][sl], 0));
                        k_read_one<<<READ_BLOCKS, READ_THREADS, 0, st_comp[r]>>>(
                            (const uint4 *) d_stage[r][sl], n_vec4, d_out[r] + k);
                        CK(hipEventRecord(ev_comp[r][sl], st_comp[r]));
                    }
                }
            }
        };

        auto sync_all = [&]() {
            for (int r = 0; r < n_cards; ++r) {
                CK(hipSetDevice(r));
                CK(hipStreamSynchronize(st_comp[r]));
                CK(hipStreamSynchronize(st_copy[r]));
            }
        };

        // Warmup
        exec_one_iter(0, 0, true);
        sync_all();

        std::vector<double> times_us;
        times_us.reserve(reps);
        for (int rep = 0; rep < reps; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                // Only clear d_out in the separate verification pass so memset doesn't pollute timing.
                exec_one_iter(it, it * K, false);
            }
            sync_all();
            const auto t1 = std::chrono::steady_clock::now();
            times_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / iters);
        }

        // Separate correctness verification pass on the final schedule (not timed).
        if (strcmp(mode, "sdma-copy") != 0) {
            exec_one_iter(iters - 1, 0, true);
            sync_all();
            for (int r = 0; r < n_cards; ++r) {
                uint32_t got[MAX_K] = {};
                CK(hipSetDevice(r));
                CK(hipMemcpy(got, d_out[r], K * sizeof(uint32_t), hipMemcpyDeviceToHost));
                for (int k = 0; k < K; ++k) {
                    if (got[k] != exp_chk[r][k]) {
                        ++st.bad;
                        if (st.bad <= 3) {
                            fprintf(stderr, "MISMATCH mode=%s cards=%d sz=%zu K=%d dev=%d k=%d got=0x%08x exp=0x%08x\n",
                                    mode, n_cards, exp_bytes, K, r, k, got[k], exp_chk[r][k]);
                        }
                    }
                }
            }
        } else {
            // Verify last copied expert actually landed in HBM2 staging.
            exec_one_iter(iters - 1, 0, false);
            sync_all();
            for (int r = 0; r < n_cards; ++r) {
                CK(hipSetDevice(r));
                CK(hipMemset(d_out[r], 0, sizeof(uint32_t)));
                k_read_one<<<READ_BLOCKS, READ_THREADS, 0, st_comp[r]>>>(
                    (const uint4 *) d_stage[r][(K - 1) & 1], n_vec4, d_out[r]);
                CK(hipStreamSynchronize(st_comp[r]));
                uint32_t got = 0;
                CK(hipMemcpy(&got, d_out[r], sizeof(uint32_t), hipMemcpyDeviceToHost));
                if (got != exp_chk[r][K - 1]) ++st.bad;
            }
        }

        st.med_us = median(times_us);
        const double bytes_per_card = (double) exp_bytes * K;
        const double bytes_agg = bytes_per_card * n_cards;
        st.bw_agg_gbs = (bytes_agg / (st.med_us * 1e-6)) / 1e9;
        st.bw_card_gbs = (bytes_per_card / (st.med_us * 1e-6)) / 1e9;
        st.us_per_exp = st.med_us / K;
        total_bad += st.bad;
        return st;
    };

    const std::vector<const char *> modes = {"hbm2", "zc-noncoh", "zc-coh", "sdma-copy", "sdma+read-1s", "sdma+read-2s"};

    for (size_t exp_bytes : exp_sizes) {
        // Initialize host pools and HBM2 pool with exact slot geometry for this block size.
        const size_t n_slots_host = pool_bytes / exp_bytes;
        const size_t n_slots_hbm = hbm_pool_bytes / exp_bytes;
        for (int r = 0; r < max_cards; ++r) {
            fill_pool((uint32_t *) h_noncoh[r], n_slots_host, exp_bytes);
            memcpy(h_coh[r], h_noncoh[r], n_slots_host * exp_bytes);
            CK(hipSetDevice(r));
            CK(hipMemcpy(d_hbm[r], h_noncoh[r], n_slots_hbm * exp_bytes, hipMemcpyHostToDevice));
        }

        const std::vector<int> ks = (exp_bytes == 900ULL * 1024ULL) ? ks_for_900k : std::vector<int>{4};
        for (int K : ks) {
            printf("\n=== expert = %zu KiB, K = %d experts/card/step (%.2f MiB/card) ===\n",
                   exp_bytes >> 10, K, (exp_bytes * K) / (double)(1ULL << 20));
            printf("%-13s | %-28s | %-28s | bad\n",
                   "mode", "1-card: GB/s  (us/exp)", max_cards == 2 ? "2-card: agg GB/s  (per-card, us/exp)" : "2-card: n/a");
            printf("--------------+------------------------------+--------------------------------------+----\n");

            for (const char * mode : modes) {
                const BenchStats s1 = run_case(1, exp_bytes, K, mode);
                BenchStats s2{};
                if (max_cards == 2) s2 = run_case(2, exp_bytes, K, mode);

                if (max_cards == 2) {
                    printf("%-13s | %6.2f GB/s  (%7.1f us)    | %6.2f GB/s  (%5.2f/card, %7.1f us) | %d\n",
                           mode, s1.bw_agg_gbs, s1.us_per_exp,
                           s2.bw_agg_gbs, s2.bw_card_gbs, s2.us_per_exp, s1.bad + s2.bad);
                } else {
                    printf("%-13s | %6.2f GB/s  (%7.1f us)    | %-36s | %d\n",
                           mode, s1.bw_agg_gbs, s1.us_per_exp, "-", s1.bad);
                }

                // Capture reference numbers for the NemoChonk-95B projection table.
                const BenchStats & ref = (max_cards == 2) ? s2 : s1;
                if (exp_bytes == 900ULL * 1024ULL && K == 5) {
                    if (strcmp(mode, "hbm2") == 0) proj_hbm_gbs = ref.bw_agg_gbs;
                    if (strcmp(mode, "sdma-copy") == 0) proj_sdma_gbs = ref.bw_agg_gbs;
                    if (strcmp(mode, "sdma+read-2s") == 0) proj_sdma2_gbs = ref.bw_agg_gbs;
                    if (strcmp(mode, "zc-noncoh") == 0) proj_zc_noncoh_gbs = ref.bw_agg_gbs;
                    if (strcmp(mode, "zc-coh") == 0) proj_zc_coh_gbs = ref.bw_agg_gbs;
                }
                if (exp_bytes == (4096ULL << 10) && strcmp(mode, "sdma+read-2s") == 0) {
                    proj_prefill_sdma_gbs = ref.bw_agg_gbs;
                }
            }
        }
    }

    // Print calibrated NemoChonk-Nano-95B-A7B-Preview projection using measured 900 KiB K=5 bandwidths.
    if (proj_hbm_gbs > 0.0) {
        const double trunk_gb = 5.5;
        const double active_exp_gb = 0.937;       // 1.763B active routed params * 0.53125 B (MXFP4)
        const double fixed_ovh_ms = 2.5;          // launch + P2P sync floor across 44..72 sublayers
        const double trunk_ms = (trunk_gb / (proj_hbm_gbs * 0.80)) * 1e3 + fixed_ovh_ms;
        const double best_zc = std::max(proj_zc_noncoh_gbs, proj_zc_coh_gbs);

        printf("\n=== Calibrated NemoChonk-Nano-95B-A7B-Preview Decode Projection (%d card%s, B=1 plain, MXFP4) ===\n",
               max_cards, max_cards == 2 ? "s" : "");
        printf("Inputs: HBM2=%.1f GB/s (trunk floor=%.1f ms) | sdma+read-2s=%.2f GB/s | best zero-copy=%.2f GB/s\n",
               proj_hbm_gbs, trunk_ms, proj_sdma2_gbs, best_zc);
        printf("  hit rate | miss MB/tok | sdma+read-2s tok/s | zero-copy tok/s\n");
        printf("-----------+-------------+--------------------+----------------\n");
        for (double h : {0.0, 0.48, 0.70, 0.80, 0.90}) {
            const double miss_gb = (1.0 - h) * active_exp_gb;
            const double hit_ms = (h * active_exp_gb / (proj_hbm_gbs * 0.80)) * 1e3;
            const double t_sdma = trunk_ms + hit_ms + (proj_sdma2_gbs > 0 ? (miss_gb / proj_sdma2_gbs) * 1e3 : 0);
            const double t_zc   = trunk_ms + hit_ms + (best_zc > 0 ? (miss_gb / best_zc) * 1e3 : 0);
            printf("   %5.0f%%  |   %6.0f MB |      %6.1f tok/s  |    %6.1f tok/s\n",
                   h * 100.0, miss_gb * 1e3, 1000.0 / t_sdma, 1000.0 / t_zc);
        }
        if (proj_prefill_sdma_gbs > 0.0) {
            const double cold_exp_gb = 24.9; // ~23.2 GiB non-cached experts streamed once per prefill chunk
            const double chunk_s = cold_exp_gb / proj_prefill_sdma_gbs;
            printf("Prefill PCIe ceiling (24.9 GB cold experts @ %.2f GB/s): pp512=%.0f | pp1024=%.0f | pp2048=%.0f tok/s\n",
                   proj_prefill_sdma_gbs, 512.0 / chunk_s, 1024.0 / chunk_s, 2048.0 / chunk_s);
        }
    }

    printf("\nTOTAL bad checksums: %d\n", total_bad);

    for (int r = 0; r < max_cards; ++r) {
        CK(hipSetDevice(r));
        for (int s = 0; s < 2; ++s) {
            CK(hipEventDestroy(ev_copy[r][s]));
            CK(hipEventDestroy(ev_comp[r][s]));
        }
        CK(hipStreamDestroy(st_comp[r]));
        CK(hipStreamDestroy(st_copy[r]));
        CK(hipFree(d_out[r]));
        CK(hipFree(d_stage[r][0]));
        CK(hipFree(d_stage[r][1]));
        CK(hipFree(d_hbm[r]));
        CK(hipHostFree(h_noncoh[r]));
        CK(hipHostFree(h_coh[r]));
    }
    return total_bad ? 1 : 0;
}
