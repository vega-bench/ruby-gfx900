// kv_rotor.hip - kernels of the low-bit rotated KV cache (formats, rotation and window: kv_rotor.h). gfx9, wave64.
//
// Attention over n keys, split-K:
//   k_kv_rotor_attn  (chunk, pack of NQ q heads), blocks of one wave. A lane holds 8 dims, so a key takes 16 (D = 128) or 32 (D = 256)
//                    lanes and a wave works on 4 or 2 keys at once, each its own online softmax: a key's score is a sum over lanes
//                    within a row (DPP, one ds_swizzle more for 32), with no LDS memory and no barrier in the kernel.
//   k_kv_rotor_comb  one block a q head: merges the chunks, then R^T once.
#include "kv_rotor.h"
#include "g9_dot.h"
#include <stdexcept>
#include <string>

// host reference and kernels round alike whatever the file's -ffp-contract is
#pragma clang fp contract(off)

namespace g9 {
namespace {

__constant__ KvRotorTab g_kvr_tab = kv_rotor_make_tab();

constexpr float KVR_LOG2E = 1.4426950408889634f;
constexpr float KVR_NONE = -3e30f;   // the maximum of no keys

// e^x, x <= 0: v_exp_f32 alone. Its zero below 2^-126 is right for a softmax weight, exp2f's five instructions for denormals are not needed
__device__ __forceinline__ float kvr_exp(float x) {
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
    return __builtin_amdgcn_exp2f(x * KVR_LOG2E);
#else
    return exp2f(x * KVR_LOG2E);
#endif
}

// ---- the rotation, a tuple a lane; tuple j sits in lane j of a wave (or j + 32), so tuple j ^ o is lane ^ o. Every lane of the row active.
template <int D> __device__ __forceinline__ void kvr_butterfly(float * x, int j, int s) {
    if (4 << s >= D) return;
    const bool up = (j >> s) & 1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float o = __shfl_xor(x[i], 1 << s, 64);
        x[i] = up ? o - x[i] : x[i] + o;
    }
}
template <int D> __device__ __forceinline__ void kvr_rotate(float * x, int j, int rot, int n_stage) {
    if (n_stage < 0) return;
    const float in[4] = {x[0], x[1], x[2], x[3]};
    kvr_so4(g_kvr_tab.m[rot], in, x);
#pragma unroll
    for (int s = 0; s < 6; ++s)
        if (s < n_stage) kvr_butterfly<D>(x, j, s);
    const float sc = kvr_stage_scale(n_stage);
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] *= sc;
}
template <int D> __device__ __forceinline__ void kvr_inv_rotate(float * x, int j, int rot, int n_stage) {
    if (n_stage < 0) return;
#pragma unroll
    for (int s = 5; s >= 0; --s)
        if (s < n_stage) kvr_butterfly<D>(x, j, s);
    const float sc = kvr_stage_scale(n_stage);
    const float in[4] = {x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc};
    kvr_so4_t(g_kvr_tab.m[rot], in, x);
}

// ---- store: a row takes D / 4 lanes; K and V rows of a (token, KV head) alternate
template <KvQuantType T, int D>
__device__ __forceinline__ void kvr_store_row(const float (& x)[4], uint32_t h01, uint32_t h23, int j, uint8_t * out) {
    if constexpr (T == KvQuantType::F16) {
        ((uint2 *) out)[j] = make_uint2(h01, h23);
    } else {
        // the group's range, over its 16 lanes
        float lo = x[0], hi = x[0];
#pragma unroll
        for (int i = 1; i < 4; ++i) { lo = x[i] < lo ? x[i] : lo; hi = x[i] > hi ? x[i] : hi; }
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            const float l = __shfl_xor(lo, o, 64), h = __shfl_xor(hi, o, 64);
            lo = l < lo ? l : lo; hi = h > hi ? h : hi;
        }
        const KvrQ q = kvr_fit(T, lo, hi);
        uint32_t * w = (uint32_t *) out;
        if constexpr (T == KvQuantType::ROTOR4) {
            const uint32_t c = kvr_code4(x[0], q) | kvr_code4(x[1], q) << 4 | kvr_code4(x[2], q) << 8 | kvr_code4(x[3], q) << 12;
            const uint32_t c1 = __shfl_xor(c, 1, 64);
            if (!(j & 1)) w[j >> 1] = c | c1 << 16;
            if (!(j & 15)) w[D / 8 + (j >> 4)] = q.hdr;
        } else {
            w[j] = ((uint32_t) kvr_code8(x[0], q) & 255u) | ((uint32_t) kvr_code8(x[1], q) & 255u) << 8 |
                   ((uint32_t) kvr_code8(x[2], q) & 255u) << 16 | (uint32_t) kvr_code8(x[3], q) << 24;
            if (!(j & 15)) w[D / 4 + (j >> 4)] = q.hdr;
        }
    }
}

template <KvQuantType TY, int D>
__global__ void __launch_bounds__(256)
k_kv_rotor_store(const float * __restrict__ k, const float * __restrict__ v, uint8_t * __restrict__ kq, uint8_t * __restrict__ vq,
                 uint16_t * __restrict__ kf, uint16_t * __restrict__ vf, const int * __restrict__ d_pos, int p0, int T, int n_kvh,
                 int seed, int n_stage, int n_sink, int n_ring) {
    constexpr int NT = D / 4;
    constexpr KvQuantType KTY = kv_rotor_k_type(TY), VTY = kv_rotor_v_type(TY);
    const int64_t gl = (int64_t) blockIdx.x * 256 + threadIdx.x;
    const int row = (int) (gl / NT), j = (int) (gl % NT);
    const int kv = row >> 1, t = kv / n_kvh, kvh = kv % n_kvh;
    const bool is_v = row & 1;
    if (t >= T) return;   // the whole row
    const int pos = (d_pos ? *d_pos : p0) + t;

    const float4 in = ((const float4 *) ((is_v ? v : k) + (size_t) kv * D))[j];
    float x[4] = {in.x, in.y, in.z, in.w};
    kvr_rotate<D>(x, j, kvr_rotor_of(j, kvh, seed), n_stage);
    const uint32_t h01 = (uint32_t) kvr_f2h(x[0]) | (uint32_t) kvr_f2h(x[1]) << 16;
    const uint32_t h23 = (uint32_t) kvr_f2h(x[2]) | (uint32_t) kvr_f2h(x[3]) << 16;

    const size_t at = (size_t) pos * n_kvh + kvh;
    if (is_v) kvr_store_row<VTY, D>(x, h01, h23, j, vq + at * kv_rotor_row_bytes(VTY, D));
    else      kvr_store_row<KTY, D>(x, h01, h23, j, kq + at * kv_rotor_row_bytes(KTY, D));
    // the fp16 window. Of a batch longer than the ring only the last n_ring tokens go there: one writer a row
    if (kf && (pos < n_sink || T - 1 - t < n_ring)) {
        const size_t r = (size_t) kvr_win_row(pos, n_sink, n_ring) * n_kvh + kvh;
        ((uint2 *) ((is_v ? vf : kf) + r * D))[j] = make_uint2(h01, h23);
    }
}

// rows [rows][D], row r of q head r % (n_kvh G)
template <int D>
__global__ void __launch_bounds__(256)
k_kv_rotor_rotate(const float * q, float * out, int rows, int G, int n_kvh, int seed, int n_stage, bool inv) {
    constexpr int NT = D / 4;
    const int64_t gl = (int64_t) blockIdx.x * 256 + threadIdx.x;
    const int row = (int) (gl / NT), j = (int) (gl % NT);
    if (row >= rows) return;
    const float4 in = ((const float4 *) (q + (size_t) row * D))[j];
    float x[4] = {in.x, in.y, in.z, in.w};
    const int rot = kvr_rotor_of(j, (row / G) % n_kvh, seed);
    if (inv) kvr_inv_rotate<D>(x, j, rot, n_stage);
    else     kvr_rotate<D>(x, j, rot, n_stage);
    ((float4 *) (out + (size_t) row * D))[j] = make_float4(x[0], x[1], x[2], x[3]);
}

template <KvQuantType TY, int D>
__global__ void __launch_bounds__(256)
k_kv_rotor_dequant(const uint8_t * __restrict__ rq, float * __restrict__ out, int t0, int n, int n_kvh, int seed, int n_stage) {
    constexpr int NT = D / 4;
    const int64_t gl = (int64_t) blockIdx.x * 256 + threadIdx.x;
    const int row = (int) (gl / NT), j = (int) (gl % NT);
    if (row >= n * n_kvh) return;
    const uint8_t * p = rq + ((size_t) t0 * n_kvh + row) * kv_rotor_row_bytes(TY, D);
    float x[4];
    if constexpr (TY == KvQuantType::F16) {
        const uint2 h = ((const uint2 *) p)[j];
        x[0] = kvr_h2f((uint16_t) h.x); x[1] = kvr_h2f((uint16_t) (h.x >> 16));
        x[2] = kvr_h2f((uint16_t) h.y); x[3] = kvr_h2f((uint16_t) (h.y >> 16));
    } else {
        constexpr bool Q4 = TY == KvQuantType::ROTOR4;
        const uint32_t * w = (const uint32_t *) p;
        const uint32_t hdr = w[(Q4 ? D / 8 : D / 4) + (j >> 4)];
        const uint32_t c = Q4 ? w[j >> 1] >> (16 * (j & 1)) : w[j];
        const float s = kvr_h2f((uint16_t) hdr), z = kvr_h2f((uint16_t) (hdr >> 16));
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = fmaf(s, Q4 ? (float) ((c >> (4 * i)) & 15u) : (float) (int8_t) (c >> (8 * i)), z);
    }
    kvr_inv_rotate<D>(x, j, kvr_rotor_of(j, row % n_kvh, seed), n_stage);
    ((float4 *) (out + (size_t) row * D))[j] = make_float4(x[0], x[1], x[2], x[3]);
}

// ---- the scan

// sum over the LN = 16 or 32 lanes of a key
template <int LN> __device__ __forceinline__ float kvr_sum(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
    if (LN == 32) v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F));   // xor 16
    v += g9_dppf<0x128>(v);   // row_ror 8, row_ror 4, quad_perm [2,3,0,1], [1,0,3,2]: as in g9_sum64
    v += g9_dppf<0x124>(v);
    v += g9_dppf<0x4E>(v);
    v += g9_dppf<0xB1>(v);
#else
    for (int o = LN / 2; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
#endif
    return v;
}

// a lane's 8 dims of a K or V row as loaded, and as x = z + s f
struct KvrRaw { uint32_t w0, w1, w2, w3, hdr; };
struct Kvr8 { float f[8]; float s, z; };

// base: the same for the whole wave, off: the lane's row from there. An SGPR pair and a 32-bit VGPR offset, global_load's own address form
template <KvQuantType TY, int D> __device__ __forceinline__ KvrRaw kvr_load(const uint8_t * base, uint32_t off, int l) {
    if constexpr (TY == KvQuantType::F16) {
        const uint4 u = *(const uint4 *) (base + (size_t) (off + (uint32_t) l * 16u));
        return {u.x, u.y, u.z, u.w, 0u};
    } else {
        const uint32_t hdr = *(const uint32_t *) (base + (TY == KvQuantType::Q8_0 ? D : D / 2) + (size_t) (off + (uint32_t) (l >> 3) * 4u));
        if constexpr (TY == KvQuantType::Q8_0) {
            const uint2 u = *(const uint2 *) (base + (size_t) (off + (uint32_t) l * 8u));
            return {u.x, u.y, 0u, 0u, hdr};
        } else {
            return {*(const uint32_t *) (base + (size_t) (off + (uint32_t) l * 4u)), 0u, 0u, 0u, hdr};
        }
    }
}
// LLVM would turn the two masks and 8 conversions of 8 nibbles into 8 v_bfe_u32 and 8 conversions
__device__ __forceinline__ void kvr_keep(uint32_t & a, uint32_t & b) {
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
    asm("" : "+v"(a), "+v"(b));
#else
    (void) a; (void) b;
#endif
}
// v_cvt_f32_ubyte0 .. 3 all the way: no table, no LDS. A signed byte b is read as b + 128 with a zero of -128 s
template <KvQuantType TY> __device__ __forceinline__ void kvr_open(const KvrRaw & r, Kvr8 & x) {
    if constexpr (TY == KvQuantType::F16) {
        const uint32_t w[4] = {r.w0, r.w1, r.w2, r.w3};
#pragma unroll
        for (int i = 0; i < 4; ++i) { x.f[2 * i] = kvr_h2f((uint16_t) w[i]); x.f[2 * i + 1] = kvr_h2f((uint16_t) (w[i] >> 16)); }
        x.s = 1.0f; x.z = 0.0f;
    } else {
        constexpr bool Q4 = TY == KvQuantType::ROTOR4;
        uint32_t a = Q4 ? r.w0 & 0x0F0F0F0Fu : r.w0 ^ 0x80808080u;
        uint32_t b = Q4 ? (r.w0 >> 4) & 0x0F0F0F0Fu : r.w1 ^ 0x80808080u;
        kvr_keep(a, b);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x.f[Q4 ? 2 * i     : i]     = (float) ((a >> (8 * i)) & 255u);
            x.f[Q4 ? 2 * i + 1 : i + 4] = (float) ((b >> (8 * i)) & 255u);
        }
        x.s = kvr_h2f((uint16_t) r.hdr);
        x.z = Q4 ? kvr_h2f((uint16_t) (r.hdr >> 16)) : -128.0f * x.s;
    }
}

// a q head's state in a lane: its 8 dims of scale q and their sum, the online softmax (maximum m, sum l of the weights relative to it),
// and sum(p x) = o + z (z: the rows' zeros, the same for the 8 dims)
struct KvrHead { float q[8], qs, m, l, z, o[8]; };

template <KvQuantType TY, int D, int NQ>
__device__ __forceinline__ void kvr_key(KvrHead (& hd)[NQ], const KvrRaw & kr, const KvrRaw & vr, bool on) {
    constexpr KvQuantType KTY = kv_rotor_k_type(TY), VTY = kv_rotor_v_type(TY);
    constexpr bool K_LOWBIT = KTY != KvQuantType::F16;
    constexpr bool V_LOWBIT = VTY != KvQuantType::F16;
    float w[NQ];
    {
        Kvr8 k;
        kvr_open<KTY>(kr, k);
#pragma unroll
        for (int h = 0; h < NQ; ++h) {
            KvrHead & H = hd[h];
            float d = H.q[0] * k.f[0];
#pragma unroll
            for (int i = 1; i < 8; ++i) d = fmaf(H.q[i], k.f[i], d);
            if constexpr (K_LOWBIT) d = fmaf(k.s, d, k.z * H.qs);
            const float sc = kvr_sum<D / 8>(d);
            // a new maximum rescales the sums; O(log n) of n keys do, the others skip the 8 multiplies
            if (on && sc > H.m) {
                const float a = kvr_exp(H.m - sc);
                H.m = sc; H.l *= a; H.z *= a;
#pragma unroll
                for (int i = 0; i < 8; ++i) H.o[i] *= a;
            }
            w[h] = on ? kvr_exp(sc - H.m) : 0.0f;
        }
    }
    Kvr8 v;
    kvr_open<VTY>(vr, v);
#pragma unroll
    for (int h = 0; h < NQ; ++h) {
        KvrHead & H = hd[h];
        H.l += w[h];
        float ws = w[h];
        if constexpr (V_LOWBIT) { ws = w[h] * v.s; H.z = fmaf(w[h], v.z, H.z); }
#pragma unroll
        for (int i = 0; i < 8; ++i) H.o[i] = fmaf(ws, v.f[i], H.o[i]);
    }
}

// part: [q head][chunk][D] weighted sums relative to the chunk's maximum, then [q head][chunk] (maximum, sum of weights)
template <KvQuantType TY, int D, int NQ, bool IDX>
__global__ void __launch_bounds__(64)
k_kv_rotor_attn(const float * __restrict__ q, const uint8_t * __restrict__ kq, const uint8_t * __restrict__ vq,
                const uint16_t * __restrict__ kf, const uint16_t * __restrict__ vf, const int * __restrict__ idx, int n_idx,
                const int * __restrict__ d_pos, int p0, int n_kvh, int G, int n_sink, int n_recent, int n_ring, float scale,
                float * __restrict__ part) {
    constexpr int LN = D / 8, SW = 64 / LN;   // lanes a key, keys a wave
    constexpr KvQuantType KTY = kv_rotor_k_type(TY), VTY = kv_rotor_v_type(TY);
    constexpr size_t RBK = kv_rotor_row_bytes(KTY, D), RBV = kv_rotor_row_bytes(VTY, D);
    const int lane = threadIdx.x, l = lane % LN, sub = lane / LN;
    const int nch = gridDim.x, c = blockIdx.x, h0 = blockIdx.y * NQ, kvh = h0 / G;
    const int step = nch * SW;   // keys are dealt to the waves SW at a time, round robin
    const int n_kv = (d_pos ? *d_pos : p0) + 1;

    KvrHead hd[NQ];
#pragma unroll
    for (int h = 0; h < NQ; ++h) {
        const float4 * qp = (const float4 *) (q + (size_t) (h0 + h) * D) + 2 * l;
        const float4 a = qp[0], b = qp[1];
        const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { hd[h].q[i] = v[i] * scale; s += hd[h].q[i]; hd[h].o[i] = 0.0f; }
        hd[h].qs = s; hd[h].m = KVR_NONE; hd[h].l = 0.0f; hd[h].z = 0.0f;
    }

    // the fp16 window's keys: [0, sink) and [rec, n_kv)
    const bool win = TY != KvQuantType::F16 && kf != nullptr;
    const int sink = win ? min(n_sink, n_kv) : 0, rec = win ? max(sink, n_kv - n_recent) : n_kv;

    const uint32_t rsk = (uint32_t) n_kvh * (uint32_t) RBK, rsv = (uint32_t) n_kvh * (uint32_t) RBV, fs = (uint32_t) n_kvh * D * 2u;   // bytes a token
    const uint8_t * kb = kq + kvh * RBK, * vb = vq + kvh * RBV;
    const auto window_key = [&](int t, bool on) {
        const uint32_t o = (uint32_t) kvr_win_row(t, n_sink, n_ring) * fs;
        const KvrRaw kr = kvr_load<KvQuantType::F16, D>((const uint8_t *) (kf + kvh * D), o, l);
        const KvrRaw vr = kvr_load<KvQuantType::F16, D>((const uint8_t *) (vf + kvh * D), o, l);
        kvr_key<KvQuantType::F16, D, NQ>(hd, kr, vr, on);
    };

    // The loops' counts are the wave's, not the lane's: the last pass may have fewer than SW keys, its other lanes read a row they
    // are allowed to and weigh it 0. The next pass's rows are on their way while this one's are worked on.
    if constexpr (!IDX) {
        const int hi = rec;
        const auto load = [&](int j, bool & on, KvrRaw & kr, KvrRaw & vr) {
            on = sub < hi - j;
            const uint32_t ok = on ? (uint32_t) sub * rsk : 0u;
            const uint32_t ov = on ? (uint32_t) sub * rsv : 0u;
            kr = kvr_load<KTY, D>(kb + (size_t) j * rsk, ok, l);
            vr = kvr_load<VTY, D>(vb + (size_t) j * rsv, ov, l);
        };
        int j = sink + c * SW;
        if (j < hi) {
            KvrRaw kr[2], vr[2];
            bool on[2];
            load(j, on[0], kr[0], vr[0]);
            // two copies of the body, a row's registers each: one copy would wait for the next rows only to move them
#pragma clang loop unroll(disable)
            while (true) {
                j += step;
                const bool m1 = j < hi;
                load(m1 ? j : j - step, on[1], kr[1], vr[1]);
                kvr_key<TY, D, NQ>(hd, kr[0], vr[0], on[0]);
                if (!m1) break;
                j += step;
                const bool m0 = j < hi;
                load(m0 ? j : j - step, on[0], kr[0], vr[0]);
                kvr_key<TY, D, NQ>(hd, kr[1], vr[1], on[1]);
                if (!m0) break;
            }
        }
        const int nf = win ? sink + (n_kv - rec) : 0;
#pragma clang loop unroll(disable)
        for (int f = c * SW; f < nf; f += step) {
            const bool on1 = sub < nf - f;
            const int i = on1 ? f + sub : f;
            window_key(i < sink ? i : rec + (i - sink), on1);
        }
    } else {
        // idx two passes ahead (tn), the rows one ahead. Row offsets are 32 bits here: a K or V buffer below 4 GB
        const auto index = [&](int j) { const int i = j + sub; return i < n_idx ? idx[i] : -1; };
        const auto load = [&](int t, bool & on, KvrRaw & kr, KvrRaw & vr) {
            on = t >= sink && t < rec;
            const uint32_t ok = on ? (uint32_t) t * rsk : 0u;
            const uint32_t ov = on ? (uint32_t) t * rsv : 0u;
            kr = kvr_load<KTY, D>(kb, ok, l);
            vr = kvr_load<VTY, D>(vb, ov, l);
        };
        int j = c * SW, t = j < n_idx ? index(j) : -1, tn = j + step < n_idx ? index(j + step) : -1;
        bool on;
        KvrRaw kr, vr;
        load(t, on, kr, vr);
#pragma clang loop unroll(disable)
        for (; j < n_idx; j += step) {
            const int t1 = tn;
            tn = j + 2 * step < n_idx ? index(j + 2 * step) : -1;
            bool on1;
            KvrRaw kr1, vr1;
            load(t1, on1, kr1, vr1);
            kvr_key<TY, D, NQ>(hd, kr, vr, on);
            if (win && ((t >= 0 && t < sink) || (t >= rec && t < n_kv))) window_key(t, true);
            t = t1; on = on1; kr = kr1; vr = vr1;
        }
    }

    // ---- the wave's keys' sums into one, then out
    float2 * ml = (float2 *) (part + (size_t) gridDim.y * NQ * nch * D);
#pragma unroll
    for (int h = 0; h < NQ; ++h) {
        KvrHead & H = hd[h];
#pragma unroll
        for (int i = 0; i < 8; ++i) H.o[i] += H.z;
#pragma unroll
        for (int o = LN; o < 64; o <<= 1) {
            const float m1 = fmaxf(H.m, __shfl_xor(H.m, o, 64)), a = kvr_exp(H.m - m1);
            H.m = m1; H.l *= a; H.l += __shfl_xor(H.l, o, 64);
#pragma unroll
            for (int i = 0; i < 8; ++i) { H.o[i] *= a; H.o[i] += __shfl_xor(H.o[i], o, 64); }
        }
        const size_t r = (size_t) (h0 + h) * nch + c;
        if (lane == 0) ml[r] = make_float2(H.m, H.l);
        if (lane < LN) {
            float4 * p = (float4 *) (part + r * D) + 2 * lane;
            p[0] = make_float4(H.o[0], H.o[1], H.o[2], H.o[3]);
            p[1] = make_float4(H.o[4], H.o[5], H.o[6], H.o[7]);
        }
    }
}

template <int D>
__global__ void __launch_bounds__(256)
k_kv_rotor_comb(const float * __restrict__ part, float * __restrict__ out, int nch, int G, int seed, int n_stage) {
    constexpr int NT = D / 4, NS = 256 / NT;   // a tuple a lane; NS groups of lanes share the chunks
    __shared__ float w[KV_ROTOR_MAX_CHUNKS];
    __shared__ float rs[2][4];                 // the waves' maxima, sums of weights
    alignas(16) __shared__ float4 so[NS][NT];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63, h = blockIdx.x, j = tid % NT, g = tid / NT;
    const float2 * mlp = (const float2 *) (part + (size_t) gridDim.x * nch * D) + (size_t) h * nch;
    const float2 ml = tid < nch ? mlp[tid] : make_float2(KVR_NONE, 0.0f);
    float m = ml.x;
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 64));
    if (lane == 0) rs[0][wave] = m;
    __syncthreads();
    m = fmaxf(fmaxf(rs[0][0], rs[0][1]), fmaxf(rs[0][2], rs[0][3]));
    const float wt = kvr_exp(ml.x - m);
    w[tid] = wt;
    float s = wt * ml.y;
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
    if (lane == 0) rs[1][wave] = s;
    __syncthreads();

    // four chunks' loads out at a time
    const float4 * pp = (const float4 *) (part + (size_t) h * nch * D) + j;
    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma clang loop unroll(disable)
    for (int c = g; c < nch; c += 4 * NS) {
        float4 x[4];
        float f[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int cu = c + u * NS, ci = cu < nch ? cu : c;
            x[u] = pp[(size_t) ci * NT];
            f[u] = cu < nch ? w[ci] : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            a.x = fmaf(f[u], x[u].x, a.x); a.y = fmaf(f[u], x[u].y, a.y);
            a.z = fmaf(f[u], x[u].z, a.z); a.w = fmaf(f[u], x[u].w, a.w);
        }
    }
    so[g][j] = a;
    __syncthreads();
    if (g) return;
    const float sum = (rs[1][0] + rs[1][1]) + (rs[1][2] + rs[1][3]);
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int i = 0; i < NS; ++i) { const float4 v = so[i][j]; x[0] += v.x; x[1] += v.y; x[2] += v.z; x[3] += v.w; }
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] *= inv;
    kvr_inv_rotate<D>(x, j, kvr_rotor_of(j, h / G, seed), n_stage);
    ((float4 *) (out + (size_t) h * D))[j] = make_float4(x[0], x[1], x[2], x[3]);
}

// ---- host side

[[noreturn]] void kvr_bad(const char * what) { throw std::invalid_argument(std::string("kv_rotor: ") + what); }

void kvr_check(const KvRotorCache & c) {
    if (c.D != 128 && c.D != 256) kvr_bad("head_dim must be 128 or 256");
    if (c.n_kvh < 1) kvr_bad("n_kvh");
    if (c.p.n_stage > (c.D == 128 ? 5 : 6)) kvr_bad("n_stage > log2(head_dim / 4)");
    if (c.p.seed < 0) kvr_bad("seed < 0");
    if (!c.kf != !c.vf) kvr_bad("one half of the fp16 window");
    if (c.kf && c.type == KvQuantType::F16) kvr_bad("an fp16 cache has no window");
    if (c.kf && (c.p.n_sink < 0 || c.p.n_recent < 0 || c.p.n_ring < 1 || c.p.n_ring < c.p.n_recent)) kvr_bad("n_sink / n_recent / n_ring");
}

template <int V> using KvrInt = std::integral_constant<int, V>;
template <KvQuantType V> using KvrType = std::integral_constant<KvQuantType, V>;
template <class F> void kvr_with_d(int D, F && f) { if (D == 128) f(KvrInt<128>()); else f(KvrInt<256>()); }
template <class F> void kvr_with_type(KvQuantType t, F && f) {
    switch (t) {
        case KvQuantType::F16:    f(KvrType<KvQuantType::F16>());    return;
        case KvQuantType::Q8_0:   f(KvrType<KvQuantType::Q8_0>());   return;
        case KvQuantType::ROTOR4: f(KvrType<KvQuantType::ROTOR4>()); return;
        case KvQuantType::F16_Q8: f(KvrType<KvQuantType::F16_Q8>()); return;
    }
    kvr_bad("type");
}
template <class F> void kvr_with_row_type(KvQuantType t, F && f) {
    switch (t) {
        case KvQuantType::F16:    f(KvrType<KvQuantType::F16>());    return;
        case KvQuantType::Q8_0:   f(KvrType<KvQuantType::Q8_0>());   return;
        case KvQuantType::ROTOR4: f(KvrType<KvQuantType::ROTOR4>()); return;
        default: break;
    }
    kvr_bad("row type");
}
int kvr_grid(int64_t rows, int D) { return (int) ((rows * (D / 4) + 255) / 256); }
// q heads a scan block takes: a K / V load serves all of them
int kvr_pack(int G) { return G % 4 == 0 ? 4 : G % 2 == 0 ? 2 : 1; }

} // namespace

void kv_rotor_store_f32(hipStream_t st, const KvRotorCache & c, const float * k, const float * v, int T, int p0, const int * d_pos) {
    kvr_check(c);
    if (T < 1) return;
    const int grid = kvr_grid((int64_t) T * c.n_kvh * 2, c.D);
    kvr_with_type(c.type, [&](auto ty) { kvr_with_d(c.D, [&](auto d) {
        k_kv_rotor_store<decltype(ty)::value, decltype(d)::value><<<grid, 256, 0, st>>>(k, v, c.k, c.v, c.kf, c.vf, d_pos, p0, T, c.n_kvh, c.p.seed, c.p.n_stage, c.p.n_sink, c.p.n_ring);
    }); });
}

void kv_rotor_rotate_q(hipStream_t st, const KvRotorCache & c, const float * q, float * qr, int G, bool inverse) {
    kvr_check(c);
    if (G < 1) kvr_bad("G");
    const int rows = c.n_kvh * G, grid = kvr_grid(rows, c.D);
    kvr_with_d(c.D, [&](auto d) {
        k_kv_rotor_rotate<decltype(d)::value><<<grid, 256, 0, st>>>(q, qr, rows, G, c.n_kvh, c.p.seed, c.p.n_stage, inverse);
    });
}

// About 32 keys a lane group at least, and about 1024 waves over all q heads at most: the card's 256 SIMDs, 4 deep
int kv_rotor_chunks(const KvRotorCache & c, int G, int n_keys) {
    kvr_check(c);
    if (G < 1) kvr_bad("G");
    const int keys_wave = 512 / c.D, packs = c.n_kvh * G / kvr_pack(G);
    const int cap = max(16, min(KV_ROTOR_MAX_CHUNKS, 1024 / packs));
    return max(1, min(cap, n_keys / (32 * keys_wave)));
}
size_t kv_rotor_part_bytes(const KvRotorCache & c, int G, int nch) { return (size_t) c.n_kvh * G * nch * (c.D + 2) * sizeof(float); }

void kv_rotor_attn_decode(hipStream_t st, const KvRotorCache & c, const float * qr, int G, float scale, int p0, const int * d_pos,
                          const int * idx, int n_idx, int nch, float * part, float * out) {
    kvr_check(c);
    if (G < 1) kvr_bad("G");
    if (nch < 1 || nch > KV_ROTOR_MAX_CHUNKS) kvr_bad("nch");
    const int Hq = c.n_kvh * G, nq = kvr_pack(G);
    kvr_with_type(c.type, [&](auto ty) { kvr_with_d(c.D, [&](auto d) {
        constexpr KvQuantType TY = decltype(ty)::value;
        constexpr int D = decltype(d)::value;
        const auto go = [&](auto n) {
            constexpr int NQ = decltype(n)::value;
            const dim3 grid(nch, Hq / NQ);
            if (idx) k_kv_rotor_attn<TY, D, NQ, true><<<grid, 64, 0, st>>>(qr, c.k, c.v, c.kf, c.vf, idx, n_idx, d_pos, p0, c.n_kvh, G, c.p.n_sink, c.p.n_recent, c.p.n_ring, scale, part);
            else     k_kv_rotor_attn<TY, D, NQ, false><<<grid, 64, 0, st>>>(qr, c.k, c.v, c.kf, c.vf, idx, n_idx, d_pos, p0, c.n_kvh, G, c.p.n_sink, c.p.n_recent, c.p.n_ring, scale, part);
        };
        if (nq == 4) go(KvrInt<4>()); else if (nq == 2) go(KvrInt<2>()); else go(KvrInt<1>());
        k_kv_rotor_comb<D><<<Hq, 256, 0, st>>>(part, out, nch, G, c.p.seed, c.p.n_stage);
    }); });
}

void kv_rotor_dequant_row(hipStream_t st, const KvRotorCache & c, bool is_v, int t0, int n, float * out, bool raw) {
    kvr_check(c);
    if (n < 1) return;
    const int grid = kvr_grid((int64_t) n * c.n_kvh, c.D);
    const KvQuantType rt = is_v ? kv_rotor_v_type(c.type) : kv_rotor_k_type(c.type);
    kvr_with_row_type(rt, [&](auto ty) { kvr_with_d(c.D, [&](auto d) {
        k_kv_rotor_dequant<decltype(ty)::value, decltype(d)::value><<<grid, 256, 0, st>>>(is_v ? c.v : c.k, out, t0, n, c.n_kvh, c.p.seed, raw ? -1 : c.p.n_stage);
    }); });
}

} // namespace g9
