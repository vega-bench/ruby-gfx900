// kv_rotor.h - low-bit KV cache: rotated 4-bit (ROTOR4), q8_0 and fp16 rows, with fp16 attention sinks and a recent window.
//
// The rotation R of a head's D dims (D = 128 / 256), one matrix for K, V and Q of a KV head:
//   1. SO(4): dims 4j .. 4j + 3 (a tuple) times M = L(p) R(q), the left / right isoclinic rotors of two unit quaternions. 16 fixed
//      pairs with integer components and norms, picked for a small largest |M_ij| (0.62 .. 0.68), so M is the same float bits on every
//      compiler; tuple j of KV head h uses pair (j + h + seed) % 16.
//   2. n_stage butterflies: stage s maps tuples (j, j ^ 2^s) to ((a + b), (a - b)) / sqrt(2). 2 stages mix 16 dims; 4 stages
//      (the default) mix 64, exactly one quantisation group: an outlier channel's energy ends up in all of its group's codes.
// R is orthogonal: <R q, R k> = <q, k>. Q is rotated once a step, the scan works on rotated K and V as stored, and the attention
// output is rotated back once.
//
// Rows, per (token, KV head), groups of 64 dims:   bytes a row (D = 128 / 256)
//   F16      half x[D]                                  256 / 512
//   Q8_0     int8 q[D],            u32 hdr[D / 64]      136 / 272    x = s q
//   ROTOR4   u4 q[D] (low first),  u32 hdr[D / 64]       72 / 144    x = z + s q          (4.5 bits a dim, 3.56x below F16)
//   hdr = half s | half z << 16 (q8_0: z = 0). The codes are in front, so a wave's loads of a row are one contiguous run.
//
// The fp16 window: rows [0, n_sink) hold the first tokens, rows n_sink + pos % n_ring the latest ones (rotated, like all rows). Every
// store writes the low-bit row too (write-through), so a token that leaves the window needs no work: the scan reads its other row.
// After a rollback of r tokens the ring still has the last n_recent tokens if n_ring >= n_recent + r; keep that much slack
// (speculative decoding), or store the window's tokens again.
#pragma once
#include <hip/hip_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

namespace g9 {

enum class KvQuantType { F16 = 0, Q8_0 = 1, ROTOR4 = 2, F16_Q8 = 3 };

constexpr KvQuantType kv_rotor_k_type(KvQuantType t) { return t == KvQuantType::F16_Q8 ? KvQuantType::F16 : t; }
constexpr KvQuantType kv_rotor_v_type(KvQuantType t) { return t == KvQuantType::F16_Q8 ? KvQuantType::Q8_0 : t; }

struct KvRotorParams {
    int seed     = 0;     // shifts the rotor pairs (e.g. the layer)
    int n_stage  = 4;     // butterfly stages, 0 .. log2(D / 4); -1: no rotation at all (plain q8_0 / q4 rows)
    int n_sink   = 4;     // fp16 window: the first n_sink tokens ..
    int n_recent = 64;    // .. and the last n_recent ones
    int n_ring   = 128;   // rows of the recent ring, >= n_recent (+ the longest rollback)
};

constexpr int KV_ROTOR_GROUP = 64;       // dims a scale
constexpr int KV_ROTOR_MAX_CHUNKS = 256; // of kv_rotor_attn_decode

constexpr size_t kv_rotor_row_bytes(KvQuantType t, int D) {
    return t == KvQuantType::F16 ? (size_t) D * 2 : (size_t) (t == KvQuantType::Q8_0 ? D : D / 2) + (size_t) (D / KV_ROTOR_GROUP) * 4;
}
constexpr size_t kv_rotor_k_row_bytes(KvQuantType t, int D) { return kv_rotor_row_bytes(kv_rotor_k_type(t), D); }
constexpr size_t kv_rotor_v_row_bytes(KvQuantType t, int D) { return kv_rotor_row_bytes(kv_rotor_v_type(t), D); }

// One layer's cache: the caller's device buffers and their shape. K and V rows: [token][n_kvh][kv_rotor_row_bytes(type, D)];
// kf / vf: [n_sink + n_ring][n_kvh][D] halves, both null for no fp16 window (type F16 needs none).
struct KvRotorCache {
    KvQuantType type = KvQuantType::ROTOR4;
    int D = 0, n_kvh = 1;
    uint8_t * k = nullptr, * v = nullptr;
    uint16_t * kf = nullptr, * vf = nullptr;
    KvRotorParams p;
};
inline size_t kv_rotor_cache_bytes(const KvRotorCache & c, int n_ctx) { return (size_t) n_ctx * c.n_kvh * kv_rotor_row_bytes(c.type, c.D); }
inline size_t kv_rotor_window_bytes(const KvRotorCache & c) { return (size_t) (c.p.n_sink + c.p.n_ring) * c.n_kvh * c.D * 2; }

// ---- launches (kv_rotor.hip). All of them may be recorded into a HIP graph: a token's position is *d_pos on the device if d_pos is
// not null, else p0. They throw std::invalid_argument on a shape the kernels do not have.

// rotate, quantise and write tokens pos .. pos + T - 1; k, v: [T][n_kvh][D]. T = 1: a decode step.
void kv_rotor_store_f32(hipStream_t st, const KvRotorCache & c, const float * k, const float * v, int T, int p0, const int * d_pos = nullptr);
// qr = R q (inverse: R^T q); [n_kvh * G][D], G q heads a KV head. In place is fine.
void kv_rotor_rotate_q(hipStream_t st, const KvRotorCache & c, const float * q, float * qr, int G, bool inverse = false);
// chunks to split up to n_keys keys into, and the scratch they need. A graph is made once for its largest n_keys.
int kv_rotor_chunks(const KvRotorCache & c, int G, int n_keys);
size_t kv_rotor_part_bytes(const KvRotorCache & c, int G, int nch);
// out[h] = softmax(scale q_h K^T) V over keys 0 .. pos (idx null), or over the n_idx tokens idx[] (entries outside 0 .. pos are skipped).
// qr: rotated by kv_rotor_rotate_q; out: [n_kvh * G][D], rotated back.
// With idx a row's byte offset is 32 bits: c.k and c.v below 4 GB each. n_idx is a host value: a graph holds it.
void kv_rotor_attn_decode(hipStream_t st, const KvRotorCache & c, const float * qr, int G, float scale, int p0, const int * d_pos,
                          const int * idx, int n_idx, int nch, float * part, float * out);
// tokens t0 .. t0 + n - 1 of the low-bit K (or V) rows as f32 [n][n_kvh][D], rotated back unless raw
void kv_rotor_dequant_row(hipStream_t st, const KvRotorCache & c, bool is_v, int t0, int n, float * out, bool raw = false);

// ---- arithmetic shared by the kernels and the host reference. Every product-sum is an explicit fmaf or a lone operation, so host and
// device give the same bits with or without fp contraction.

__host__ __device__ inline uint32_t kvr_f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
__host__ __device__ inline float kvr_u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

// f32 -> f16, ties to even (v_cvt_f16_f32)
__host__ __device__ inline uint16_t kvr_f2h(float f) {
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
    return __builtin_bit_cast(uint16_t, (_Float16) f);
#else
    const uint32_t u = kvr_f2u(f), sg = (u >> 16) & 0x8000u, a = u & 0x7fffffffu;
    if (a >= 0x7f800000u) return (uint16_t) (sg | (a > 0x7f800000u ? 0x7e00u : 0x7c00u));
    if (a >= 0x477ff000u) return (uint16_t) (sg | 0x7c00u);
    if (a < 0x38800000u) return (uint16_t) (sg | (uint32_t) rintf(kvr_u2f(a) * 16777216.0f));   // below 2^-14: units of 2^-24
    const uint32_t m = a - 0x38000000u;
    return (uint16_t) (sg | ((m + 0x0fffu + ((m >> 13) & 1u)) >> 13));
#endif
}
__host__ __device__ inline float kvr_h2f(uint16_t h) {
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
    return (float) __builtin_bit_cast(_Float16, h);
#else
    const uint32_t sg = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 0x3ffu;
    if (e == 0) return kvr_u2f(sg | kvr_f2u((float) m * (1.0f / 16777216.0f)));
    return kvr_u2f(sg | (e == 31 ? 0x7f800000u : (e + 112u) << 23) | (m << 13));
#endif
}

// the 16 rotor pairs: integer quaternions (w, x, y, z) and their norms
constexpr int KV_ROTOR_P[16][5] = {
    { 7,  1, -1, -7, 10}, { 7,  1, -7,  1, 10}, { 1,  7,  1, -7, 10}, { 1, -7, -1,  7, 10}, { 1, -7,  1,  7, 10}, { 1,  7, -1,  7, 10},
    { 3,  6, -2,  0,  7}, {-1,  7,  7, -1, 10}, { 2,  0, -9,  6, 11}, {-7, -1,  1, -7, 10}, {-1,  8, -4,  0,  9}, {-7,  1, -7,  1, 10},
    {-9, -2,  0,  6, 11}, {-6, -2, -3,  0,  7}, { 0, -1, -8, -4,  9}, { 2,  2, -8,  7, 11}};
constexpr int KV_ROTOR_Q[16][5] = {
    {-1,  7,  1, -7, 10}, { 0,  2, -9,  6, 11}, { 3,  0, -2,  6,  7}, { 8,  1,  0,  4,  9}, {-1, -7, -7,  1, 10}, { 6,  9,  2,  0, 11},
    {-1,  7, -1,  7, 10}, {-4,  0, -8,  1,  9}, {-1,  7, -7, -1, 10}, {-3, -6,  0,  2,  7}, { 7, -1,  7,  1, 10}, {-2,  8, -7,  2, 11},
    { 1,  7,  1,  7, 10}, {-1,  7,  7, -1, 10}, {-7, -1, -7, -1, 10}, {-1,  7,  7,  1, 10}};
struct alignas(16) KvRotorTab { float m[16][4][4]; };
constexpr KvRotorTab kv_rotor_make_tab() {
    KvRotorTab t{};
    for (int r = 0; r < 16; ++r) {
        const int * p = KV_ROTOR_P[r], * q = KV_ROTOR_Q[r];
        const int L[4][4] = {{p[0], -p[1], -p[2], -p[3]}, {p[1], p[0], -p[3], p[2]}, {p[2], p[3], p[0], -p[1]}, {p[3], -p[2], p[1], p[0]}};
        const int R[4][4] = {{q[0], -q[1], -q[2], -q[3]}, {q[1], q[0], q[3], -q[2]}, {q[2], -q[3], q[0], q[1]}, {q[3], q[2], -q[1], q[0]}};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) {
                int s = 0;
                for (int k = 0; k < 4; ++k) s += L[i][k] * R[k][j];
                t.m[r][i][j] = (float) s / (float) (p[4] * q[4]);   // one correctly rounded division
            }
    }
    return t;
}
constexpr bool kv_rotor_norms_ok() {
    for (int r = 0; r < 16; ++r) {
        int a = 0, b = 0;
        for (int i = 0; i < 4; ++i) { a += KV_ROTOR_P[r][i] * KV_ROTOR_P[r][i]; b += KV_ROTOR_Q[r][i] * KV_ROTOR_Q[r][i]; }
        if (a != KV_ROTOR_P[r][4] * KV_ROTOR_P[r][4] || b != KV_ROTOR_Q[r][4] * KV_ROTOR_Q[r][4]) return false;
    }
    return true;
}
static_assert(kv_rotor_norms_ok(), "kv_rotor: unit quaternions");

__host__ __device__ inline int kvr_rotor_of(int tuple, int kvh, int seed) { return (tuple + kvh + seed) & 15; }
// 2^(-n / 2), exact for even n
__host__ __device__ inline float kvr_stage_scale(int n) {
    const float e = kvr_u2f((uint32_t) (127 - (n >> 1)) << 23);
    return (n & 1) ? e * 0.70710678118654752f : e;
}
// y = M x / y = M^T x
__host__ __device__ inline void kvr_so4(const float m[4][4], const float x[4], float y[4]) {
    y[0] = fmaf(m[0][3], x[3], fmaf(m[0][2], x[2], fmaf(m[0][1], x[1], m[0][0] * x[0])));
    y[1] = fmaf(m[1][3], x[3], fmaf(m[1][2], x[2], fmaf(m[1][1], x[1], m[1][0] * x[0])));
    y[2] = fmaf(m[2][3], x[3], fmaf(m[2][2], x[2], fmaf(m[2][1], x[1], m[2][0] * x[0])));
    y[3] = fmaf(m[3][3], x[3], fmaf(m[3][2], x[2], fmaf(m[3][1], x[1], m[3][0] * x[0])));
}
__host__ __device__ inline void kvr_so4_t(const float m[4][4], const float x[4], float y[4]) {
    y[0] = fmaf(m[3][0], x[3], fmaf(m[2][0], x[2], fmaf(m[1][0], x[1], m[0][0] * x[0])));
    y[1] = fmaf(m[3][1], x[3], fmaf(m[2][1], x[2], fmaf(m[1][1], x[1], m[0][1] * x[0])));
    y[2] = fmaf(m[3][2], x[3], fmaf(m[2][2], x[2], fmaf(m[1][2], x[1], m[0][2] * x[0])));
    y[3] = fmaf(m[3][3], x[3], fmaf(m[2][3], x[2], fmaf(m[1][3], x[1], m[0][3] * x[0])));
}

// a group's header from its range, and the codes. They are fitted to the scale and zero as stored (halves), not to the exact ones.
struct KvrQ { uint32_t hdr; float inv, z; };
__host__ __device__ inline KvrQ kvr_fit(KvQuantType t, float lo, float hi) {
    float s, z = 0.0f;
    if (t == KvQuantType::ROTOR4) {
        z = kvr_h2f(kvr_f2h(lo + 0.0f));   // + 0: a zero of either sign is stored as +0
        s = (hi - lo) * (1.0f / 15.0f);
    } else {
        s = (-lo > hi ? -lo : hi) * (1.0f / 127.0f);
    }
    const uint16_t sh = kvr_f2h(s);
    const float sf = kvr_h2f(sh);
    return {(uint32_t) sh | ((uint32_t) kvr_f2h(z) << 16), sf > 0.0f ? 1.0f / sf : 0.0f, z};
}
__host__ __device__ inline uint32_t kvr_code4(float x, const KvrQ & q) {
    const float d = x - q.z;
    return (uint32_t) (int) fminf(fmaxf(rintf(d * q.inv), 0.0f), 15.0f);
}
__host__ __device__ inline int kvr_code8(float x, const KvrQ & q) { return (int) fminf(fmaxf(rintf(x * q.inv), -127.0f), 127.0f); }

// the fp16 window's row of a position (sink rows first, then the ring)
__host__ __device__ inline int kvr_win_row(int pos, int n_sink, int n_ring) { return pos < n_sink ? pos : n_sink + pos % n_ring; }

// ---- host reference: the same bits as the kernels' rows
inline const KvRotorTab & kv_rotor_tab() { static constexpr KvRotorTab t = kv_rotor_make_tab(); return t; }

// y = R x (y may be x)
inline void kv_rotor_ref_rotate(const float * x, float * y, int D, int kvh, const KvRotorParams & p) {
    if (p.n_stage < 0) { memmove(y, x, (size_t) D * 4); return; }
    const int nt = D / 4;
    for (int j = 0; j < nt; ++j) {
        const float in[4] = {x[4 * j], x[4 * j + 1], x[4 * j + 2], x[4 * j + 3]};
        kvr_so4(kv_rotor_tab().m[kvr_rotor_of(j, kvh, p.seed)], in, y + 4 * j);
    }
    for (int s = 0; s < p.n_stage; ++s)
        for (int j = 0; j < nt; ++j)
            if (!((j >> s) & 1))
                for (int i = 0; i < 4; ++i) {
                    float & a = y[4 * j + i], & b = y[4 * (j | 1 << s) + i];
                    const float u = a + b, w = a - b;
                    a = u; b = w;
                }
    const float sc = kvr_stage_scale(p.n_stage);
    for (int i = 0; i < D; ++i) y[i] *= sc;
}
// x = R^T y (x may be y)
inline void kv_rotor_ref_inv_rotate(const float * y, float * x, int D, int kvh, const KvRotorParams & p) {
    memmove(x, y, (size_t) D * 4);
    if (p.n_stage < 0) return;
    const int nt = D / 4;
    for (int s = p.n_stage - 1; s >= 0; --s)
        for (int j = 0; j < nt; ++j)
            if (!((j >> s) & 1))
                for (int i = 0; i < 4; ++i) {
                    float & a = x[4 * j + i], & b = x[4 * (j | 1 << s) + i];
                    const float u = a + b, w = a - b;
                    a = u; b = w;
                }
    const float sc = kvr_stage_scale(p.n_stage);
    for (int j = 0; j < nt; ++j) {
        const float in[4] = {x[4 * j] * sc, x[4 * j + 1] * sc, x[4 * j + 2] * sc, x[4 * j + 3] * sc};
        kvr_so4_t(kv_rotor_tab().m[kvr_rotor_of(j, kvh, p.seed)], in, x + 4 * j);
    }
}
// one row's bytes from (rotated) values
inline void kv_rotor_ref_pack(KvQuantType t, const float * x, int D, uint8_t * row) {
    if (t == KvQuantType::F16) {
        for (int i = 0; i < D; ++i) { const uint16_t h = kvr_f2h(x[i]); memcpy(row + 2 * i, &h, 2); }
        return;
    }
    const bool q4 = t == KvQuantType::ROTOR4;
    if (q4) memset(row, 0, (size_t) D / 2);
    for (int g = 0; g < D / KV_ROTOR_GROUP; ++g) {
        const float * xg = x + g * KV_ROTOR_GROUP;
        float lo = xg[0], hi = xg[0];
        for (int i = 1; i < KV_ROTOR_GROUP; ++i) { lo = xg[i] < lo ? xg[i] : lo; hi = xg[i] > hi ? xg[i] : hi; }
        const KvrQ q = kvr_fit(t, lo, hi);
        memcpy(row + (q4 ? D / 2 : D) + 4 * g, &q.hdr, 4);
        for (int i = 0; i < KV_ROTOR_GROUP; ++i) {
            const int d = g * KV_ROTOR_GROUP + i;
            if (q4) row[d / 2] = (uint8_t) (row[d / 2] | kvr_code4(xg[i], q) << (4 * (d & 1)));
            else    row[d] = (uint8_t) kvr_code8(xg[i], q);
        }
    }
}
inline void kv_rotor_ref_unpack(KvQuantType t, const uint8_t * row, int D, float * x) {
    for (int d = 0; d < D; ++d) {
        if (t == KvQuantType::F16) { uint16_t h; memcpy(&h, row + 2 * d, 2); x[d] = kvr_h2f(h); continue; }
        const bool q4 = t == KvQuantType::ROTOR4;
        uint32_t hdr;
        memcpy(&hdr, row + (q4 ? D / 2 : D) + 4 * (d / KV_ROTOR_GROUP), 4);
        const float c = q4 ? (float) ((row[d / 2] >> (4 * (d & 1))) & 15) : (float) (int8_t) row[d];
        x[d] = fmaf(kvr_h2f((uint16_t) hdr), c, kvr_h2f((uint16_t) (hdr >> 16)));
    }
}
// x -> row bytes -> y
inline void kv_rotor_ref_pack_unpack(KvQuantType t, const float * x, int D, uint8_t * row, float * y) {
    kv_rotor_ref_pack(t, x, D, row);
    kv_rotor_ref_unpack(t, row, D, y);
}

} // namespace g9
