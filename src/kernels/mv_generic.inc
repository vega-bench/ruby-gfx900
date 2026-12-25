// The generic v4 matvec kernels (included by the mv_generic_*.hip units): one lane per row, split-K over the waves of a
// block, LDS reduce (no float atomics: gfx906 has none, they become CAS loops). The per-block arithmetic is ggml-cuda's
// vec_dot_*_q8_1 (vecdotq.cuh, vendored, MIT), so the result is llama.cpp's MMVQ math up to float summation order. Fast
// per-type kernels (mv_fast.inc) replace these for the hot types; this one is the exact-math baseline and the fallback.
#include "mv_common.cuh"

namespace g9 {

template <ggml_type T>
static __device__ __forceinline__ float block_dot(const void * x, const block_q8_1 * y) {
    float s = 0.0f;
#pragma unroll
    for (int kqs = 0; kqs < QT<T>::qi; kqs += QT<T>::vdr) s += QT<T>::vd(x, y, kqs);
    return s;
}

template <ggml_type T, int NT>
static __device__ __forceinline__ void mv_q8_body(const uint8_t * __restrict__ Wm, const block_q8_1 * __restrict__ y, int64_t ystride,
        float * __restrict__ out, int64_t ostride, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes, int64_t pstride) {
    constexpr int BS = QT<T>::bs, G = g_of(BS), W = G * BS / 4, BPQ = QT<T>::qk / QK8_1;
    extern __shared__ float red[];
    const int S = blockDim.x / 64;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const int wg = blockIdx.y * S + wave, SG = S * gridDim.y;   // split-K over blockIdx.y too (partials)
    const uint8_t * base = Wm + (size_t) blockIdx.x * rg_bytes;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int j = wg; j < nsb_full; j += SG) {
        uint32_t wv[W];
        load_sb<W>(base + (size_t) j * W * 256, lane, wv);
#pragma unroll
        for (int b = 0; b < G; ++b)
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] += block_dot<T>((const uint8_t *) wv + b * BS, y + t * ystride + (int64_t) (j * G + b) * BPQ);
    }
    if (rem && wg == nsb_full % SG) {
        const int j = nsb_full;
        uint32_t wv[W];
        const uint8_t * sb = base + (size_t) j * W * 256;
#pragma unroll
        for (int w = 0; w < W; ++w) wv[w] = w < W_tail ? ((const GAS uint32_t *) (sb + w * 256))[lane] : 0u;
#pragma unroll
        for (int b = 0; b < G - 1; ++b)
            if (b < rem)
#pragma unroll
                for (int t = 0; t < NT; ++t) acc[t] += block_dot<T>((const uint8_t *) wv + b * BS, y + t * ystride + (int64_t) (j * G + b) * BPQ);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) red[(t * S + wave) * 64 + lane] = acc[t];
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float s = 0.0f;
            for (int w = 0; w < S; ++w) s += red[(t * S + w) * 64 + lane];
            if (row < N) out[blockIdx.y * pstride + t * ostride + row] = s;
        }
    }
}

template <ggml_type T, int NT>
__global__ void __launch_bounds__(512) k_mv_q8(const uint8_t * __restrict__ Wm, const block_q8_1 * __restrict__ y, int64_t ystride,
        float * __restrict__ out, int64_t ostride, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes, int64_t pstride) {
    mv_q8_body<T, NT>(Wm, y, ystride, out, ostride, N, nsb_full, rem, W_tail, rg_bytes, pstride);
}

// MoE decode: the selected experts in one launch, blockIdx.z = the slot, its matrix ids[z] (read on the device)
template <ggml_type T>
__global__ void __launch_bounds__(512) k_mv_q8_ids(const uint8_t * __restrict__ W0, const uint8_t * const * __restrict__ exps, size_t mat_bytes, const int * __restrict__ ids,
        const block_q8_1 * __restrict__ y, int64_t yz, float * __restrict__ out, int64_t oz, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes) {
    const int z = blockIdx.z;
    const int e = ids[z];
    mv_q8_body<T, 1>(exps ? exps[e] : W0 + (size_t) e * mat_bytes, y + z * yz, 0, out + z * oz, 0, N, nsb_full, rem, W_tail, rg_bytes, 0);
}

template <ggml_type T>
__global__ void __launch_bounds__(512) k_mv_q8_ids2(const uint8_t * __restrict__ Wa, const uint8_t * __restrict__ Wb, const uint8_t * const * __restrict__ expsa, const uint8_t * const * __restrict__ expsb, size_t mat_bytes,
        const int * __restrict__ ids, int nz, const block_q8_1 * __restrict__ y, int64_t yz, float * __restrict__ oa, float * __restrict__ ob,
        int64_t oz, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes) {
    const bool b = (int) blockIdx.z >= nz;
    const int z = b ? blockIdx.z - nz : blockIdx.z;
    const int e = ids[z];
    const uint8_t * const * ex = b ? expsb : expsa;
    mv_q8_body<T, 1>(ex ? ex[e] : (b ? Wb : Wa) + (size_t) e * mat_bytes, y + z * yz, 0, (b ? ob : oa) + z * oz, 0, N, nsb_full, rem, W_tail, rg_bytes, 0);
}

template <ggml_type T, int NT>
__global__ void __launch_bounds__(512) k_mv_q8_items(const uint8_t * __restrict__ W0, const uint8_t * const * __restrict__ exps, size_t mat_bytes, const int2 * __restrict__ items,
        const block_q8_1 * __restrict__ y, int64_t ys, float * __restrict__ out, int64_t os, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes) {
    const int2 it = items[blockIdx.z];
    mv_q8_body<T, NT>(exps ? exps[it.x] : W0 + (size_t) it.x * mat_bytes, y + (int64_t) it.y * ys, ys, out + (int64_t) it.y * os, os, N, nsb_full, rem, W_tail, rg_bytes, 0);
}

template <ggml_type T, int NT>
void mvk_gen(const DevMat & Wd, int64_t m, const void * y, int64_t ys, float * out, int64_t os, int ks, int64_t ps, hipStream_t s) {
    const V4Layout & L = Wd.L;
    const int S = waves_for(L);
    k_mv_q8<T, NT><<<dim3((unsigned) L.n_rg, ks), 64 * S, NT * S * 64 * sizeof(float), s>>>(Wd.mat(m), (const block_q8_1 *) y, ys, out, os,
        (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, ps);
}
template <ggml_type T, int NT> int mvk_gen_scratch() {
    static const int r = [] { hipFuncAttributes a{};
        return hipFuncGetAttributes(&a, (const void *) k_mv_q8<T, NT>) == hipSuccess ? (int) a.localSizeBytes : 0; }();
    return r;
}

template <ggml_type T>
void mvk_gen_ids(const DevMat & W, const int * ids, int nz, const block_q8_1 * y, int64_t yz, float * out, int64_t oz, hipStream_t s) {
    const V4Layout & L = W.L;
    const int S = ids_waves(L);
    const dim3 grid((unsigned) L.n_rg, 1, (unsigned) nz);
    k_mv_q8_ids<T><<<grid, 64 * S, S * 64 * sizeof(float), s>>>(W.d, W.exps, L.mat_bytes, ids, y, yz, out, oz, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail,
        L.rg_bytes);
}
template <ggml_type T>
void mvk_gen_ids2(const DevMat & A, const DevMat & B, const int * ids, int nz, const block_q8_1 * y, int64_t yz, float * oa, float * ob, int64_t oz,
                  hipStream_t s) {
    const V4Layout & L = A.L;
    const int S = ids_waves(L);
    const dim3 grid((unsigned) L.n_rg, 1, (unsigned) (2 * nz));
    k_mv_q8_ids2<T><<<grid, 64 * S, S * 64 * sizeof(float), s>>>(A.d, B.d, A.exps, B.exps, L.mat_bytes, ids, nz, y, yz, oa, ob, oz, (int) L.N, (int) L.nsb_full,
        L.rem, L.W_tail, L.rg_bytes);
}
template <ggml_type T>
void mvk_gen_items(const DevMat & W, int nt, const int2 * it, int n, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    const V4Layout & L = W.L;
    const int S = waves_for(L);
    const dim3 grid((unsigned) L.n_rg, 1, (unsigned) n);
#define G9_IA W.d, W.exps, L.mat_bytes, it, y, ys, out, os, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes
    if (nt == 8) k_mv_q8_items<T, 8><<<grid, 64 * S, 8 * S * 64 * sizeof(float), s>>>(G9_IA);
    else if (nt == 4) k_mv_q8_items<T, 4><<<grid, 64 * S, 4 * S * 64 * sizeof(float), s>>>(G9_IA);
    else if (nt == 2) k_mv_q8_items<T, 2><<<grid, 64 * S, 2 * S * 64 * sizeof(float), s>>>(G9_IA);
    else k_mv_q8_items<T, 1><<<grid, 64 * S, 1 * S * 64 * sizeof(float), s>>>(G9_IA);
#undef G9_IA
}

#define G9_INST_GEN(T, NT) \
    template void mvk_gen<T, NT>(const DevMat &, int64_t, const void *, int64_t, float *, int64_t, int, int64_t, hipStream_t); \
    template int mvk_gen_scratch<T, NT>();
// the MoE decode launches and the prefill items
#define G9_INST_GEN_MOE(T) \
    template void mvk_gen_ids<T>(const DevMat &, const int *, int, const block_q8_1 *, int64_t, float *, int64_t, hipStream_t); \
    template void mvk_gen_ids2<T>(const DevMat &, const DevMat &, const int *, int, const block_q8_1 *, int64_t, float *, float *, int64_t, hipStream_t); \
    template void mvk_gen_items<T>(const DevMat &, int, const int2 *, int, const block_q8_1 *, int64_t, float *, int64_t, hipStream_t);
// all a type needs
#define G9_INST_GEN_ALL(T) G9_INST_GEN(T, 1) G9_INST_GEN(T, 2) G9_INST_GEN(T, 3) G9_INST_GEN(T, 4) G9_INST_GEN(T, 8) G9_INST_GEN_MOE(T)

} // namespace g9
