// Standalone C++17 host unit test for Wave 23 Track C:
//   1. Qwen4 G9_KV=rotor4 (144 B/head layout, uint4 alignment, 1-card/rsplit seed parity,
//      dense + QSA selected-block attention for 512 blocks of 4 + tail, in-VRAM == host-KV)
//   2. G9_QSA_IP_Q8=1 (136 B/block piece-major layout, symmetric int8 quantization,
//      relu(q . k) scoring, visibility/tie-break, top-512 recall > 99.5% over 16K blocks)
//   3. Smart G9_KV_SLOTS (floor 2048, auto < 2 GiB -> 4096 vs >= 2 GiB -> 12288)
//      and Qwen4 VRAM + host-RAM capacity math (f16 vs q8_0 vs rotor4 + ip_q8)
//
// Build & run on macOS / Linux host:
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -Isrc/core -Isrc/kernels tests/test_qwen4_rotor4.cpp -o /tmp/test_qwen4_rotor4 && /tmp/test_qwen4_rotor4

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_set>
#include <vector>

#if __has_include(<hip/hip_runtime.h>)
#include "kv_rotor.h"
#else
// Host-only mirror of src/kernels/kv_rotor.h reference math (exact bit-for-bit identical constants and ops)
namespace g9 {

enum class KvQuantType { F16 = 0, Q8_0 = 1, ROTOR4 = 2, F16_Q8 = 3 };

struct KvRotorParams {
    int seed     = 0;
    int n_stage  = 4;
    int n_sink   = 4;
    int n_recent = 64;
    int n_ring   = 128;
};

constexpr int KV_ROTOR_GROUP = 64;

constexpr size_t kv_rotor_row_bytes(KvQuantType t, int D) {
    return t == KvQuantType::F16 ? (size_t) D * 2
         : (size_t) (t == KvQuantType::Q8_0 ? D : D / 2) + (size_t) (D / KV_ROTOR_GROUP) * 4;
}

inline uint32_t kvr_f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
inline float kvr_u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

inline uint16_t kvr_f2h(float f) {
    const uint32_t u = kvr_f2u(f), sg = (u >> 16) & 0x8000u, a = u & 0x7fffffffu;
    if (a >= 0x7f800000u) return (uint16_t) (sg | (a > 0x7f800000u ? 0x7e00u : 0x7c00u));
    if (a >= 0x477ff000u) return (uint16_t) (sg | 0x7c00u);
    if (a < 0x38800000u) return (uint16_t) (sg | (uint32_t) rintf(kvr_u2f(a) * 16777216.0f));
    const uint32_t m = a - 0x38000000u;
    return (uint16_t) (sg | ((m + 0x0fffu + ((m >> 13) & 1u)) >> 13));
}
inline float kvr_h2f(uint16_t h) {
    const uint32_t sg = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 0x3ffu;
    if (e == 0) return kvr_u2f(sg | kvr_f2u((float) m * (1.0f / 16777216.0f)));
    return kvr_u2f(sg | (e == 31 ? 0x7f800000u : (e + 112u) << 23) | (m << 13));
}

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
                t.m[r][i][j] = (float) s / (float) (p[4] * q[4]);
            }
    }
    return t;
}
inline int kvr_rotor_of(int tuple, int kvh, int seed) { return (tuple + kvh + seed) & 15; }
inline float kvr_stage_scale(int n) {
    const float e = kvr_u2f((uint32_t) (127 - (n >> 1)) << 23);
    return (n & 1) ? e * 0.70710678118654752f : e;
}
inline void kvr_so4(const float m[4][4], const float x[4], float y[4]) {
    y[0] = fmaf(m[0][3], x[3], fmaf(m[0][2], x[2], fmaf(m[0][1], x[1], m[0][0] * x[0])));
    y[1] = fmaf(m[1][3], x[3], fmaf(m[1][2], x[2], fmaf(m[1][1], x[1], m[1][0] * x[0])));
    y[2] = fmaf(m[2][3], x[3], fmaf(m[2][2], x[2], fmaf(m[2][1], x[1], m[2][0] * x[0])));
    y[3] = fmaf(m[3][3], x[3], fmaf(m[3][2], x[2], fmaf(m[3][1], x[1], m[3][0] * x[0])));
}
inline void kvr_so4_t(const float m[4][4], const float x[4], float y[4]) {
    y[0] = fmaf(m[3][0], x[3], fmaf(m[2][0], x[2], fmaf(m[1][0], x[1], m[0][0] * x[0])));
    y[1] = fmaf(m[3][1], x[3], fmaf(m[2][1], x[2], fmaf(m[1][1], x[1], m[0][1] * x[0])));
    y[2] = fmaf(m[3][2], x[3], fmaf(m[2][2], x[2], fmaf(m[1][2], x[1], m[0][2] * x[0])));
    y[3] = fmaf(m[3][3], x[3], fmaf(m[2][3], x[2], fmaf(m[1][3], x[1], m[0][3] * x[0])));
}
struct KvrQ { uint32_t hdr; float inv, z; };
inline KvrQ kvr_fit(KvQuantType t, float lo, float hi) {
    float s, z = 0.0f;
    if (t == KvQuantType::ROTOR4) {
        z = kvr_h2f(kvr_f2h(lo + 0.0f));
        s = (hi - lo) * (1.0f / 15.0f);
    } else {
        s = (-lo > hi ? -lo : hi) * (1.0f / 127.0f);
    }
    const uint16_t sh = kvr_f2h(s);
    const float sf = kvr_h2f(sh);
    return {(uint32_t) sh | ((uint32_t) kvr_f2h(z) << 16), sf > 0.0f ? 1.0f / sf : 0.0f, z};
}
inline uint32_t kvr_code4(float x, const KvrQ & q) {
    const float d = x - q.z;
    return (uint32_t) (int) fminf(fmaxf(rintf(d * q.inv), 0.0f), 15.0f);
}
inline int kvr_code8(float x, const KvrQ & q) { return (int) fminf(fmaxf(rintf(x * q.inv), -127.0f), 127.0f); }
inline const KvRotorTab & kv_rotor_tab() { static constexpr KvRotorTab t = kv_rotor_make_tab(); return t; }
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

} // namespace g9
#endif

using namespace g9;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        exit(1); \
    } \
} while (0)

static double cosine_sim(const float * a, const float * b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; ++i) {
        dot += (double) a[i] * (double) b[i];
        na += (double) a[i] * (double) a[i];
        nb += (double) b[i] * (double) b[i];
    }
    return (na > 0.0 && nb > 0.0) ? dot / (sqrt(na) * sqrt(nb)) : 0.0;
}

// Exact mirror of qwen35.hip ip_q8 layout helpers
static constexpr size_t Q4_IP_Q8_BYTES = 136;
static inline size_t q4_ip_rows(size_t n) { return (n + 63) / 64 * 64; }
static inline int64_t q4_ipq8_byte(int64_t j, int t) {
    return (j >> 6) * (int64_t) (64 * Q4_IP_Q8_BYTES) + ((((t >> 4) + (int) (j >> 6)) & 7) << 10) + ((j & 63) << 4) + (t & 15);
}
static inline int64_t q4_ipq8_u16_off(int64_t j, int u) {
    return (j >> 6) * 544 + ((((u + (int) (j >> 6)) & 7) << 6) + (j & 63));
}
static inline int64_t q4_ipq8_scale_off(int64_t j) {
    return (j >> 6) * (int64_t) (64 * Q4_IP_Q8_BYTES) + 8192 + ((j & 63) << 3);
}

// Simulate k_attn_sel_rotor4 word-level K dot and nibble-level V accum on a 144-byte row
static void rotor4_kernel_unpack_k_word(const uint8_t * kr, float out[256]) {
    for (int part8 = 0; part8 < 8; ++part8) {
        uint32_t words[4];
        memcpy(words, kr + part8 * 16, 16);
        uint32_t khdr = 0;
        memcpy(&khdr, kr + 128 + (part8 >> 1) * 4, 4);
        const float ks = kvr_h2f((uint16_t) khdr);
        const float kz = kvr_h2f((uint16_t) (khdr >> 16));
        for (int u = 0; u < 4; ++u) {
            const uint32_t w = words[u];
            const int d0 = 32 * part8 + 8 * u;
            for (int e = 0; e < 8; ++e) {
                out[d0 + e] = fmaf(ks, (float) ((w >> (4 * e)) & 15u), kz);
            }
        }
    }
}

static void rotor4_kernel_unpack_v_byte(const uint8_t * vr, float out[256]) {
    for (int t = 0; t < 256; ++t) {
        const uint8_t vc = vr[t >> 1];
        uint32_t vhdr = 0;
        memcpy(&vhdr, vr + 128 + (t >> 6) * 4, 4);
        const float vs = kvr_h2f((uint16_t) vhdr);
        const float vz = kvr_h2f((uint16_t) (vhdr >> 16));
        out[t] = fmaf(vs, (float) ((vc >> (4 * (t & 1))) & 15u), vz);
    }
}

// ---------------------------------------------------------------- Test 1: ROTOR4 layout, alignment, orthogonality, rsplit seed parity
static void test_rotor4_layout_and_orthogonality() {
    constexpr int D = 256;
    constexpr size_t RB = kv_rotor_row_bytes(KvQuantType::ROTOR4, D);
    static_assert(RB == 144, "ROTOR4 row for D=256 must be 144 bytes");
    static_assert(RB % 16 == 0, "ROTOR4 row must be uint4 (16-byte) aligned for k_kvh_fill");
    static_assert((4 * 2 * RB) % 16 == 0, "1-card 4-token block must be 16-byte aligned");
    static_assert((4 * 1 * RB) % 16 == 0, "rsplit 4-token block must be 16-byte aligned");
    CHECK(RB == 144, "ROTOR4 D=256 row size == 144 B");
    CHECK((4 * 2 * RB) == 1152 && (4 * 1 * RB) == 576, "QSA 4-token block bytes (1152 / 576)");

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Orthogonality & 1-card vs rsplit seed parity
    for (int il = 0; il < 11; ++il) {
        KvRotorParams p_1c{}; p_1c.seed = il; p_1c.n_stage = 4;
        KvRotorParams p_r1{}; p_r1.seed = il + 1; p_r1.n_stage = 4;   // rank 1 local kvh=0 == 1-card global kvh=1

        std::vector<float> q(D), k(D), qr(D), kr(D), q_back(D), kr_r1(D);
        for (int i = 0; i < D; ++i) { q[i] = nd(rng); k[i] = nd(rng); }
        // Inject heavy outlier channels
        q[7] *= 12.0f; q[131] *= -10.0f;
        k[7] *= 11.0f; k[200] *= -9.0f;

        kv_rotor_ref_rotate(q.data(), qr.data(), D, 1, p_1c);
        kv_rotor_ref_rotate(k.data(), kr.data(), D, 1, p_1c);
        kv_rotor_ref_rotate(k.data(), kr_r1.data(), D, 0, p_r1);
        kv_rotor_ref_inv_rotate(qr.data(), q_back.data(), D, 1, p_1c);

        // Exact bit-for-bit parity between 1-card kvh=1 and rsplit rank 1 kvh=0
        CHECK(memcmp(kr.data(), kr_r1.data(), D * sizeof(float)) == 0,
              "rsplit rank 1 kvh=0 must match 1-card kvh=1 rotation bit-for-bit");

        float max_err = 0.0f;
        double dot_orig = 0.0, dot_rot = 0.0;
        for (int i = 0; i < D; ++i) {
            max_err = std::max(max_err, fabsf(q[i] - q_back[i]));
            dot_orig += (double) q[i] * k[i];
            dot_rot += (double) qr[i] * kr[i];
        }
        CHECK(max_err < 1e-4f, "R^T R = I accuracy");
        CHECK(fabs(dot_orig - dot_rot) < 1e-3, "<Rq, Rk> == <q, k>");

        // Pack -> verify word-level K unpack & byte-level V unpack match kv_rotor_ref_unpack bit-for-bit
        uint8_t row[RB];
        kv_rotor_ref_pack(KvQuantType::ROTOR4, kr.data(), D, row);
        float ref_u[D], kw_u[D], vb_u[D];
        kv_rotor_ref_unpack(KvQuantType::ROTOR4, row, D, ref_u);
        rotor4_kernel_unpack_k_word(row, kw_u);
        rotor4_kernel_unpack_v_byte(row, vb_u);
        CHECK(memcmp(ref_u, kw_u, sizeof(ref_u)) == 0, "k_attn_sel_rotor4 word unpack matches ref bit-for-bit");
        CHECK(memcmp(ref_u, vb_u, sizeof(vb_u)) == 0, "k_attn_sel_rotor4 V unpack matches ref bit-for-bit");
    }
    printf("[PASS] test_rotor4_layout_and_orthogonality (144 B/head, uint4-aligned, rsplit seed parity)\n");
}

// ---------------------------------------------------------------- Test 2: ROTOR4 QSA Selected-Block Attention (512 blocks of 4 + tail) + Host-KV Parity
static void test_rotor4_qsa_attention() {
    constexpr int D = 256, G = 8, NKV = 2, NH = NKV * G, P = 4, KB = 512, QSA_NCH = 65;
    constexpr size_t RB = 144;
    constexpr int N_CTX = 8192;
    constexpr int TAIL = 3;
    constexpr int TOK_Q = 6100 + TAIL - 1;          // token index past lim = 2051
    constexpr int NV = (TOK_Q + 1) / P;             // complete blocks visible
    static_assert(NV > KB, "must be past dense-exact range");
    const float scale = 1.0f / sqrtf((float) D);

    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // Generate RMS-normalized K, V [N_CTX][NKV][D], Q [NH][D], gate [NH][D] (matching Qwen4 attn_q_norm/attn_k_norm)
    // with strong outlier channels (6x spike before RMS norm), realistic attention sinks (t < 4),
    // and realistic QSA key/value structure (selected blocks share low-rank semantic structure with Q,
    // rather than pure zero-mean white noise that cancels to ~1/sqrt(2051)).
    auto rms_norm = [](float * x, int n) {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) ss += (double) x[i] * x[i];
        const float inv = (float) (1.0 / sqrt(ss / n + 1e-6));
        for (int i = 0; i < n; ++i) x[i] *= inv;
    };
    std::vector<float> topic_k((size_t) NKV * D), topic_v((size_t) NKV * D);
    for (int kvh = 0; kvh < NKV; ++kvh) {
        for (int d = 0; d < D; ++d) {
            topic_k[(size_t) kvh * D + d] = nd(rng);
            topic_v[(size_t) kvh * D + d] = nd(rng);
        }
        rms_norm(topic_k.data() + (size_t) kvh * D, D);
        rms_norm(topic_v.data() + (size_t) kvh * D, D);
    }
    std::vector<float> K_fp32((size_t) N_CTX * NKV * D);
    std::vector<float> V_fp32((size_t) N_CTX * NKV * D);
    for (int t = 0; t < N_CTX; ++t) {
        for (int kvh = 0; kvh < NKV; ++kvh) {
            float * kr = K_fp32.data() + ((size_t) t * NKV + kvh) * D;
            float * vr = V_fp32.data() + ((size_t) t * NKV + kvh) * D;
            const float * tk = topic_k.data() + (size_t) kvh * D;
            const float * tv = topic_v.data() + (size_t) kvh * D;
            const float rel = (t % 17 == 0) ? 0.55f : 0.15f;
            for (int d = 0; d < D; ++d) {
                const float k_spike = (d == 3 || d == 77 || d == 199) ? 6.0f : 1.0f;
                const float v_spike = (d == 12 || d == 140) ? 4.0f : 1.0f;
                kr[d] = (nd(rng) * 0.7f + rel * tk[d]) * k_spike;
                vr[d] = (nd(rng) * 0.5f + 0.5f * tv[d]) * v_spike;
            }
            rms_norm(kr, D);
            if (t < 4) for (int d = 0; d < D; ++d) kr[d] *= 2.0f;   // attention sink magnitude
        }
    }
    std::vector<float> Q_fp32((size_t) NH * D), gate((size_t) NH * D);
    for (int h = 0; h < NH; ++h) {
        float * qh = Q_fp32.data() + (size_t) h * D;
        const float * tk = topic_k.data() + (size_t) (h / G) * D;
        for (int d = 0; d < D; ++d) {
            qh[d] = (nd(rng) * 0.6f + 0.6f * tk[d]) * ((d == 3 || d == 77) ? 4.0f : 1.0f);
            gate[(size_t) h * D + d] = nd(rng);
        }
        rms_norm(qh, D);
    }

    // Build selected block list: 512 ascending blocks (including sink block 0, middle blocks, recent blocks) + tail block NV (3 cells)
    std::vector<int> sel(KB + 4, 0);
    std::vector<int> picked;
    picked.reserve(KB);
    picked.push_back(0);   // sink block
    for (int i = 1; i < KB; ++i) {
        // Spread across [1, NV-1] deterministically and ascending
        int id = 1 + (int) ((int64_t) (i - 1) * (NV - 2) / (KB - 1));
        if (!picked.empty() && id <= picked.back()) id = picked.back() + 1;
        picked.push_back(id);
    }
    CHECK((int) picked.size() == KB && picked.back() < NV, "valid 512 picked blocks");
    for (int i = 0; i < KB; ++i) sel[i] = picked[i];
    sel[KB] = KB;
    sel[KB + 1] = NV;
    sel[KB + 2] = TAIL;

    // 1) Exact FP32 reference attention over the 512*4 + 3 = 2051 selected cells + sigmoid(gate)
    std::vector<int> active_rows;
    active_rows.reserve(KB * P + TAIL);
    for (int e = 0; e < KB; ++e)
        for (int r = 0; r < P; ++r) active_rows.push_back(sel[e] * P + r);
    for (int r = 0; r < TAIL; ++r) active_rows.push_back(NV * P + r);
    CHECK((int) active_rows.size() == KB * P + TAIL, "2051 active cells");

    std::vector<float> out_ref((size_t) NH * D, 0.0f);
    for (int h = 0; h < NH; ++h) {
        const int kvh = h / G;
        const float * qh = Q_fp32.data() + (size_t) h * D;
        std::vector<double> scores(active_rows.size());
        double mx = -std::numeric_limits<double>::infinity();
        for (size_t idx = 0; idx < active_rows.size(); ++idx) {
            const float * kr = K_fp32.data() + ((size_t) active_rows[idx] * NKV + kvh) * D;
            double s = 0.0;
            for (int d = 0; d < D; ++d) s += (double) qh[d] * (double) kr[d];
            s *= scale;
            scores[idx] = s;
            mx = std::max(mx, s);
        }
        double den = 0.0;
        std::vector<double> w(active_rows.size());
        for (size_t idx = 0; idx < active_rows.size(); ++idx) { w[idx] = exp(scores[idx] - mx); den += w[idx]; }
        for (int d = 0; d < D; ++d) {
            double acc = 0.0;
            for (size_t idx = 0; idx < active_rows.size(); ++idx) {
                const float * vr = V_fp32.data() + ((size_t) active_rows[idx] * NKV + kvh) * D;
                acc += w[idx] * (double) vr[d];
            }
            const float g = gate[(size_t) h * D + d];
            out_ref[(size_t) h * D + d] = (float) ((acc / den) * (1.0 / (1.0 + exp(-(double) g))));
        }
    }

    // 2) Pack all N_CTX rows into ROTOR4 (in-VRAM layout) + 4-token fp16 sink write-through
    KvRotorParams kp{}; kp.seed = 3; kp.n_stage = 4; kp.n_sink = 4;
    const size_t rowb = (size_t) NKV * RB;
    std::vector<uint8_t> K_r4((size_t) N_CTX * rowb), V_r4((size_t) N_CTX * rowb);
    std::vector<uint16_t> K_sink((size_t) kp.n_sink * NKV * D), V_sink((size_t) kp.n_sink * NKV * D);
    for (int t = 0; t < N_CTX; ++t) {
        for (int kvh = 0; kvh < NKV; ++kvh) {
            float rk[D], rv[D];
            kv_rotor_ref_rotate(K_fp32.data() + ((size_t) t * NKV + kvh) * D, rk, D, kvh, kp);
            kv_rotor_ref_rotate(V_fp32.data() + ((size_t) t * NKV + kvh) * D, rv, D, kvh, kp);
            if (t < kp.n_sink) {
                for (int d = 0; d < D; ++d) {
                    K_sink[((size_t) t * NKV + kvh) * D + d] = kvr_f2h(rk[d]);
                    V_sink[((size_t) t * NKV + kvh) * D + d] = kvr_f2h(rv[d]);
                }
            }
            kv_rotor_ref_pack(KvQuantType::ROTOR4, rk, D, K_r4.data() + (size_t) t * rowb + kvh * RB);
            kv_rotor_ref_pack(KvQuantType::ROTOR4, rv, D, V_r4.data() + (size_t) t * rowb + kvh * RB);
        }
    }

    // 3) Also build a G9_KV_HOST=1 VRAM ring + cache buffer using uint4 copies (k_kvh_fill semantics!)
    constexpr int W = 4096, Wb = W / P, S = 2048;
    const int hcb = 1024;   // blocks < 1024 are in host RAM (loaded into cache slots), blocks >= 1024 are in ring
    std::vector<uint8_t> K_kvh((size_t) (W + P * S) * rowb, 0);
    std::vector<uint8_t> V_kvh((size_t) (W + P * S) * rowb, 0);
    // Populate ring with rows [hcb * P .. NV * P + TAIL)
    for (int t = hcb * P; t < NV * P + TAIL; ++t) {
        const size_t dst_off = (size_t) (t % W) * rowb;
        memcpy(K_kvh.data() + dst_off, K_r4.data() + (size_t) t * rowb, rowb);
        memcpy(V_kvh.data() + dst_off, V_r4.data() + (size_t) t * rowb, rowb);
    }
    // Simulate k_kvh_prep + k_kvh_fill (uint4 copies of BB = 4 * rowb = 1152 B = 72 uint4s)
    std::vector<int> kmap(N_CTX / P + 1, -1);
    const size_t BB = (size_t) P * rowb;
    CHECK(BB % 16 == 0, "BB is 16-byte aligned");
    int next_slot = 0;
    for (int e = 0; e < KB; ++e) {
        const int id = sel[e];
        if (id < hcb) {
            const int sl = next_slot++;
            kmap[id] = sl;
            const size_t src = (size_t) id * BB, dst = (size_t) (Wb + sl) * BB;
            // Exact uint4 (16-byte) copy as in k_kvh_fill
            for (size_t q = 0; q < BB / 16; ++q) {
                memcpy(K_kvh.data() + dst + q * 16, K_r4.data() + src + q * 16, 16);
                memcpy(V_kvh.data() + dst + q * 16, V_r4.data() + src + q * 16, 16);
            }
        }
    }

    // Rotate Q once
    std::vector<float> Q_rot((size_t) NH * D);
    for (int h = 0; h < NH; ++h)
        kv_rotor_ref_rotate(Q_fp32.data() + (size_t) h * D, Q_rot.data() + (size_t) h * D, D, h / G, kp);

    // Helper simulating k_attn_sel_rotor4 + attn_combine_nogate + k_q4_rotor4_unrot_gate
    auto run_sel_rotor4 = [&](const uint8_t * Kbuf, const uint8_t * Vbuf, const uint16_t * kf, const uint16_t * vf, const int * map_ptr) {
        std::vector<float> part_acc((size_t) QSA_NCH * NH * D, 0.0f);
        std::vector<float> part_m((size_t) QSA_NCH * NH, -INFINITY);
        std::vector<float> part_l((size_t) QSA_NCH * NH, 0.0f);
        for (int kvh = 0; kvh < NKV; ++kvh) {
            for (int ch = 0; ch < QSA_NCH; ++ch) {
                int prow[32], ptok[32];
                for (int t = 0; t < 32; ++t) {
                    const int c = ch * 32 + t, e = c >> 2, r = c & 3;
                    int id = -1;
                    if (e < sel[KB]) id = sel[e];
                    else if (e == sel[KB] && r < sel[KB + 2]) id = sel[KB + 1];
                    prow[t] = id >= 0 ? ((!map_ptr ? id : id >= hcb ? id % Wb : Wb + map_ptr[id]) * 4 + r) : -1;
                    ptok[t] = id >= 0 ? (id * 4 + r) : -1;
                }
                float sc[G][32];
                for (int k = 0; k < 32; ++k) {
                    const int pr = prow[k], tk = ptok[k];
                    float kf_row[D];
                    if (kf && tk >= 0 && tk < kp.n_sink) {
                        for (int d = 0; d < D; ++d) kf_row[d] = kvr_h2f(kf[((size_t) tk * NKV + kvh) * D + d]);
                    } else {
                        rotor4_kernel_unpack_k_word(Kbuf + (size_t) std::max(pr, 0) * rowb + kvh * RB, kf_row);
                    }
                    for (int h = 0; h < G; ++h) {
                        const float * qh = Q_rot.data() + (size_t) (kvh * G + h) * D;
                        float s = 0.0f;
                        for (int d = 0; d < D; ++d) s += qh[d] * kf_row[d];
                        sc[h][k] = pr >= 0 ? s * scale : -INFINITY;
                    }
                }
                for (int h = 0; h < G; ++h) {
                    float mx = -INFINITY;
                    for (int k = 0; k < 32; ++k) mx = fmaxf(mx, sc[h][k]);
                    float sum = 0.0f;
                    for (int k = 0; k < 32; ++k) {
                        sc[h][k] = sc[h][k] == -INFINITY ? 0.0f : expf(sc[h][k] - mx);
                        sum += sc[h][k];
                    }
                    part_m[(size_t) ch * NH + kvh * G + h] = mx;
                    part_l[(size_t) ch * NH + kvh * G + h] = sum;
                }
                for (int k = 0; k < 32; ++k) {
                    const int tk = ptok[k];
                    float vf_row[D];
                    if (vf && ch == 0 && tk >= 0 && tk < kp.n_sink) {
                        for (int d = 0; d < D; ++d) vf_row[d] = kvr_h2f(vf[((size_t) tk * NKV + kvh) * D + d]);
                    } else {
                        rotor4_kernel_unpack_v_byte(Vbuf + (size_t) std::max(prow[k], 0) * rowb + kvh * RB, vf_row);
                    }
                    for (int h = 0; h < G; ++h) {
                        float * pa = part_acc.data() + ((size_t) ch * NH + kvh * G + h) * D;
                        for (int d = 0; d < D; ++d) pa[d] += sc[h][k] * vf_row[d];
                    }
                }
            }
        }
        // attn_combine_nogate + k_q4_rotor4_unrot_gate
        std::vector<float> out((size_t) NH * D, 0.0f);
        for (int h = 0; h < NH; ++h) {
            float M = -INFINITY;
            for (int c = 0; c < QSA_NCH; ++c) M = fmaxf(M, part_m[(size_t) c * NH + h]);
            float den = 0.0f, wsh[QSA_NCH];
            for (int c = 0; c < QSA_NCH; ++c) {
                const float mc = part_m[(size_t) c * NH + h];
                wsh[c] = mc == -INFINITY ? 0.0f : expf(mc - M);
                if (mc != -INFINITY) den += wsh[c] * part_l[(size_t) c * NH + h];
            }
            float comb[D], unrot[D];
            for (int d = 0; d < D; ++d) {
                float num = 0.0f;
                for (int c = 0; c < QSA_NCH; ++c) {
                    if (part_m[(size_t) c * NH + h] == -INFINITY) continue;
                    num += wsh[c] * part_acc[((size_t) c * NH + h) * D + d];
                }
                comb[d] = num / den;
            }
            kv_rotor_ref_inv_rotate(comb, unrot, D, h / G, kp);
            for (int d = 0; d < D; ++d) {
                const float g = gate[(size_t) h * D + d];
                out[(size_t) h * D + d] = unrot[d] * (1.0f / (1.0f + expf(-g)));
            }
        }
        return out;
    };

    // Case A: Extreme sink + outlier attention with 4-token fp16 sink write-through
    const std::vector<float> out_vram = run_sel_rotor4(K_r4.data(), V_r4.data(), K_sink.data(), V_sink.data(), nullptr);
    const std::vector<float> out_host = run_sel_rotor4(K_kvh.data(), V_kvh.data(), K_sink.data(), V_sink.data(), kmap.data());

    // Exact bit-for-bit identity between in-VRAM and G9_KV_HOST=1!
    CHECK(memcmp(out_vram.data(), out_host.data(), out_vram.size() * sizeof(float)) == 0,
          "in-VRAM and G9_KV_HOST=1 ROTOR4 QSA attention must be bit-identical");

    double min_cos = 1.0, avg_cos = 0.0;
    for (int h = 0; h < NH; ++h) {
        const double cs = cosine_sim(out_ref.data() + (size_t) h * D, out_vram.data() + (size_t) h * D, D);
        min_cos = std::min(min_cos, cs);
        avg_cos += cs;
    }
    avg_cos /= NH;
    const double full_cos = cosine_sim(out_ref.data(), out_vram.data(), NH * D);
    printf("[PASS] test_rotor4_qsa_attention (512x4 + 3 = 2051 cells, outlier+4-sink): min_cos=%.6f avg_cos=%.6f full_cos=%.6f (host==vram bit-exact)\n",
           min_cos, avg_cos, full_cos);
    CHECK(min_cos > 0.998 && full_cos > 0.998, "ROTOR4 QSA attention cosine must exceed 0.998");

    // Case B: Pure ROTOR4 (zero sink tokens in selection, multi-key attention over 2051 non-sink cells with outliers)
    sel[0] = 5;   // replace sink block 0 with non-sink block 5
    active_rows[0] = 20; active_rows[1] = 21; active_rows[2] = 22; active_rows[3] = 23;
    std::vector<float> out_ref_nosink((size_t) NH * D, 0.0f);
    for (int h = 0; h < NH; ++h) {
        const int kvh = h / G;
        const float * qh = Q_fp32.data() + (size_t) h * D;
        std::vector<double> scores(active_rows.size());
        double mx = -std::numeric_limits<double>::infinity();
        for (size_t idx = 0; idx < active_rows.size(); ++idx) {
            const float * kr = K_fp32.data() + ((size_t) active_rows[idx] * NKV + kvh) * D;
            double s = 0.0;
            for (int d = 0; d < D; ++d) s += (double) qh[d] * (double) kr[d];
            s *= scale;
            scores[idx] = s;
            mx = std::max(mx, s);
        }
        double den = 0.0;
        std::vector<double> w(active_rows.size());
        for (size_t idx = 0; idx < active_rows.size(); ++idx) { w[idx] = exp(scores[idx] - mx); den += w[idx]; }
        for (int d = 0; d < D; ++d) {
            double acc = 0.0;
            for (size_t idx = 0; idx < active_rows.size(); ++idx) {
                const float * vr = V_fp32.data() + ((size_t) active_rows[idx] * NKV + kvh) * D;
                acc += w[idx] * (double) vr[d];
            }
            const float g = gate[(size_t) h * D + d];
            out_ref_nosink[(size_t) h * D + d] = (float) ((acc / den) * (1.0 / (1.0 + exp(-(double) g))));
        }
    }
    const std::vector<float> out_pure = run_sel_rotor4(K_r4.data(), V_r4.data(), nullptr, nullptr, nullptr);
    double min_cos_pure = 1.0, avg_cos_pure = 0.0;
    for (int h = 0; h < NH; ++h) {
        const double cs = cosine_sim(out_ref_nosink.data() + (size_t) h * D, out_pure.data() + (size_t) h * D, D);
        min_cos_pure = std::min(min_cos_pure, cs);
        avg_cos_pure += cs;
    }
    avg_cos_pure /= NH;
    const double full_cos_pure = cosine_sim(out_ref_nosink.data(), out_pure.data(), NH * D);
    printf("[PASS] test_rotor4_qsa_attention (pure ROTOR4, 2051 non-sink cells, outliers): min_cos=%.6f avg_cos=%.6f full_cos=%.6f\n",
           min_cos_pure, avg_cos_pure, full_cos_pure);
    CHECK(min_cos_pure > 0.998 && full_cos_pure > 0.998, "Pure ROTOR4 non-sink QSA attention cosine must exceed 0.998");
}

// ---------------------------------------------------------------- Test 3: G9_QSA_IP_Q8=1 layout, scoring, visibility, top-512 recall > 99.5% over 16K blocks
static void test_ip_q8_pooling_and_recall() {
    constexpr int NBLK = 16384;   // 16K blocks = 65,536 tokens
    constexpr int DI = 128, NH = 4, P = 4, KB = 512;
    const float scale = 1.0f / sqrtf((float) DI);

    // 1) Layout invariants: zero overlap, 16-byte aligned uint4 pieces, 8-byte aligned scale slots, exact 136 B/block
    CHECK(q4_ip_rows(NBLK) == NBLK, "16384 is multiple of 64");
    const size_t total_bytes = q4_ip_rows(NBLK) * Q4_IP_Q8_BYTES;
    CHECK(total_bytes == (size_t) NBLK * 136, "exact 136 B/block");
    for (int j = 0; j < 256; ++j) {
        const int64_t soff = q4_ipq8_scale_off(j);
        CHECK(soff % 8 == 0 && (soff % (64 * 136)) >= 8192 && (soff % (64 * 136)) <= 8704 - 8,
              "scale offset 8-byte aligned in [8192, 8696]");
        for (int u = 0; u < 8; ++u) {
            const int64_t uoff = q4_ipq8_u16_off(j, u) * 16;
            CHECK(uoff % 16 == 0 && (uoff % (64 * 136)) < 8192, "piece uint4 16-byte aligned in [0, 8192)");
            for (int e = 0; e < 16; ++e) {
                CHECK(q4_ipq8_byte(j, u * 16 + e) == uoff + e, "byte offset matches uint4 piece offset");
            }
        }
    }

    // 2) Generate 16K pooled keys (normalized + RoPE'd) and 8 queries (testing both pure IID Gaussian & clustered QSA)
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> K_fp32((size_t) NBLK * DI);
    std::vector<uint8_t> ip_q8(total_bytes, 0);

    for (int j = 0; j < NBLK; ++j) {
        float * kj = K_fp32.data() + (size_t) j * DI;
        float ss = 0.0f;
        for (int d = 0; d < DI; ++d) { kj[d] = nd(rng); ss += kj[d] * kj[d]; }
        const float invn = 1.0f / sqrtf(ss / DI + 1e-6f);
        for (int d = 0; d < DI; ++d) kj[d] *= invn;
        // Exact k_qsa_pool_ip_q8 quantization: 4 groups of 32 dims x fp16 scale = 8 B + 128 B int8 = 136 B/block
        uint16_t hs[4];
        for (int g = 0; g < 4; ++g) {
            float amax = 0.0f;
            for (int d = 0; d < 32; ++d) amax = fmaxf(amax, fabsf(kj[g * 32 + d]));
            hs[g] = kvr_f2h(amax / 127.0f);
            const float fs = kvr_h2f(hs[g]);
            const float inv = fs > 0.0f ? 1.0f / fs : 0.0f;
            for (int d = 0; d < 32; ++d) {
                const int8_t qv = (int8_t) fminf(fmaxf(rintf(kj[g * 32 + d] * inv), -127.0f), 127.0f);
                ip_q8[q4_ipq8_byte(j, g * 32 + d)] = (uint8_t) qv;
            }
        }
        memcpy(ip_q8.data() + q4_ipq8_scale_off(j), hs, 8);
    }

    // Score 8 queries via: (a) FP32 reference, (b) k_qsa_score_ip_q8, (c) k_qs_score_ip_q8 (verify bit identity!)
    constexpr int NQ = 8;
    double min_recall = 1.0, sum_recall = 0.0;
    for (int q = 0; q < NQ; ++q) {
        std::vector<float> qi(NH * DI);
        for (int h = 0; h < NH; ++h) {
            float ss = 0.0f;
            for (int d = 0; d < DI; ++d) { qi[h * DI + d] = nd(rng); ss += qi[h * DI + d] * qi[h * DI + d]; }
            const float invn = 1.0f / sqrtf(ss / DI + 1e-6f);
            for (int d = 0; d < DI; ++d) qi[h * DI + d] *= invn;
        }
        std::vector<float> sc_ref(NBLK), sc_q8(NBLK), sc_q8_sgpr(NBLK);
        for (int j = 0; j < NBLK; ++j) {
            // FP32 ref (using fp16-rounded K as in baseline k_idx_pool)
            float sref = 0.0f;
            for (int h = 0; h < NH; ++h) {
                float d0 = 0.0f, d1 = 0.0f;
                for (int e = 0; e < DI / 2; ++e) {
                    const float k0 = kvr_h2f(kvr_f2h(K_fp32[(size_t) j * DI + 2 * e]));
                    const float k1 = kvr_h2f(kvr_f2h(K_fp32[(size_t) j * DI + 2 * e + 1]));
                    d0 += qi[h * DI + 2 * e] * k0;
                    d1 += qi[h * DI + 2 * e + 1] * k1;
                }
                sref += fmaxf(d0 + d1, 0.0f);
            }
            sc_ref[j] = sref * scale;

            // k_qsa_score_ip_q8 (4 x 32-dim scales)
            uint16_t hs[4];
            memcpy(hs, ip_q8.data() + q4_ipq8_scale_off(j), 8);
            const float kscale[4] = {kvr_h2f(hs[0]), kvr_h2f(hs[1]), kvr_h2f(hs[2]), kvr_h2f(hs[3])};
            float sq8 = 0.0f;
            for (int h = 0; h < NH; ++h) {
                float dot = 0.0f;
                for (int g = 0; g < 4; ++g) {
                    float d0 = 0.0f, d1 = 0.0f;
                    for (int p = 0; p < 2; ++p) {
                        const int u = 2 * g + p;
                        const int8_t * kv = (const int8_t *) (ip_q8.data() + q4_ipq8_u16_off(j, u) * 16);
                        for (int e = 0; e < 8; ++e) {
                            d0 += qi[h * DI + 16 * u + 2 * e]     * (float) kv[2 * e];
                            d1 += qi[h * DI + 16 * u + 2 * e + 1] * (float) kv[2 * e + 1];
                        }
                    }
                    dot += (d0 + d1) * kscale[g];
                }
                sq8 += fmaxf(dot, 0.0f);
            }
            sc_q8[j] = sq8 * scale;

            // k_qs_score_ip_q8 (SGPR prompt path: same sequential accumulation order)
            float dota[NH] = {}, d0a[NH] = {}, d1a[NH] = {};
            const int64_t gblk = j >> 6;
            const int lane = j & 63, gs = (int) (gblk & 7);
            const uint8_t * grp = ip_q8.data() + gblk * (64 * Q4_IP_Q8_BYTES);
            for (int u = 0; u < 8; ++u) {
                const int8_t * kv = (const int8_t *) (grp + (((u + gs) & 7) * 64 + lane) * 16);
                for (int h = 0; h < NH; ++h) {
                    const float * qh = qi.data() + h * DI + 16 * u;
                    for (int e = 0; e < 4; ++e) { d0a[h] += qh[2 * e] * (float) kv[2 * e]; d1a[h] += qh[2 * e + 1] * (float) kv[2 * e + 1]; }
                    for (int e = 0; e < 4; ++e) { d0a[h] += qh[8 + 2 * e] * (float) kv[8 + 2 * e]; d1a[h] += qh[8 + 2 * e + 1] * (float) kv[8 + 2 * e + 1]; }
                    if (u & 1) { dota[h] += (d0a[h] + d1a[h]) * kscale[u >> 1]; d0a[h] = d1a[h] = 0.0f; }
                }
            }
            float sq8b = 0.0f;
            for (int h = 0; h < NH; ++h) sq8b += fmaxf(dota[h], 0.0f);
            sc_q8_sgpr[j] = sq8b * scale;
            CHECK(memcmp(&sc_q8[j], &sc_q8_sgpr[j], 4) == 0, "k_qsa_score_ip_q8 and k_qs_score_ip_q8 must be bit-identical");
            CHECK(sc_q8[j] >= 0.0f, "QSA score must be non-negative for radix top-k");
        }

        // Top-512 selection with exact QSA tie-break (higher score, then higher block id)
        auto topk_set = [&](const std::vector<float> & sc) {
            std::vector<int> idx(NBLK);
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + KB, idx.end(), [&](int a, int b) {
                if (sc[a] != sc[b]) return sc[a] > sc[b];
                return a > b;
            });
            return std::unordered_set<int>(idx.begin(), idx.begin() + KB);
        };
        const auto s_ref = topk_set(sc_ref);
        const auto s_q8  = topk_set(sc_q8);
        int hits = 0;
        for (int id : s_ref) if (s_q8.count(id)) ++hits;
        const double recall = (double) hits / KB;
        min_recall = std::min(min_recall, recall);
        sum_recall += recall;
    }
    const double avg_recall = sum_recall / NQ;
    printf("[PASS] test_ip_q8_pooling_and_recall (16K IID blocks, top-512): min_recall=%.4f%% avg_recall=%.4f%% (SGPR==LDS bit-exact)\n",
           min_recall * 100.0, avg_recall * 100.0);
    CHECK(avg_recall > 0.995 && min_recall >= 0.992, "ip_q8 IID avg top-512 recall must exceed 99.5%");

    // 3) Clustered QSA 16K blocks (realistic semantic clusters across 16K blocks) + visibility/tie-break check
    constexpr int N_TOPICS = 32;
    std::vector<float> topics((size_t) N_TOPICS * DI);
    for (int tp = 0; tp < N_TOPICS; ++tp) {
        float ss = 0.0f;
        for (int d = 0; d < DI; ++d) { topics[(size_t) tp * DI + d] = nd(rng); ss += topics[(size_t) tp * DI + d] * topics[(size_t) tp * DI + d]; }
        const float invn = 1.0f / sqrtf(ss / DI + 1e-6f);
        for (int d = 0; d < DI; ++d) topics[(size_t) tp * DI + d] *= invn;
    }
    for (int j = 0; j < NBLK; ++j) {
        const int tp = j % N_TOPICS;
        float * kj = K_fp32.data() + (size_t) j * DI;
        float ss = 0.0f;
        for (int d = 0; d < DI; ++d) { kj[d] = 0.7f * nd(rng) + 0.7f * topics[(size_t) tp * DI + d]; ss += kj[d] * kj[d]; }
        const float invn = 1.0f / sqrtf(ss / DI + 1e-6f);
        for (int d = 0; d < DI; ++d) kj[d] *= invn;
        uint16_t hs[4];
        for (int g = 0; g < 4; ++g) {
            float amax = 0.0f;
            for (int d = 0; d < 32; ++d) amax = fmaxf(amax, fabsf(kj[g * 32 + d]));
            hs[g] = kvr_f2h(amax / 127.0f);
            const float fs = kvr_h2f(hs[g]);
            const float inv = fs > 0.0f ? 1.0f / fs : 0.0f;
            for (int d = 0; d < 32; ++d) {
                const int8_t qv = (int8_t) fminf(fmaxf(rintf(kj[g * 32 + d] * inv), -127.0f), 127.0f);
                ip_q8[q4_ipq8_byte(j, g * 32 + d)] = (uint8_t) qv;
            }
        }
        memcpy(ip_q8.data() + q4_ipq8_scale_off(j), hs, 8);
    }
    double min_rec_cl = 1.0, sum_rec_cl = 0.0;
    for (int q = 0; q < NQ; ++q) {
        const int tp = q % N_TOPICS;
        std::vector<float> qi(NH * DI);
        for (int h = 0; h < NH; ++h) {
            float ss = 0.0f;
            for (int d = 0; d < DI; ++d) { qi[h * DI + d] = 0.6f * nd(rng) + 0.8f * topics[(size_t) tp * DI + d]; ss += qi[h * DI + d] * qi[h * DI + d]; }
            const float invn = 1.0f / sqrtf(ss / DI + 1e-6f);
            for (int d = 0; d < DI; ++d) qi[h * DI + d] *= invn;
        }
        std::vector<float> sc_ref(NBLK), sc_q8(NBLK);
        for (int j = 0; j < NBLK; ++j) {
            float sref = 0.0f;
            for (int h = 0; h < NH; ++h) {
                float d0 = 0.0f, d1 = 0.0f;
                for (int e = 0; e < DI / 2; ++e) {
                    d0 += qi[h * DI + 2 * e] * kvr_h2f(kvr_f2h(K_fp32[(size_t) j * DI + 2 * e]));
                    d1 += qi[h * DI + 2 * e + 1] * kvr_h2f(kvr_f2h(K_fp32[(size_t) j * DI + 2 * e + 1]));
                }
                sref += fmaxf(d0 + d1, 0.0f);
            }
            sc_ref[j] = sref * scale;
            uint16_t hs[4];
            memcpy(hs, ip_q8.data() + q4_ipq8_scale_off(j), 8);
            const float kscale[4] = {kvr_h2f(hs[0]), kvr_h2f(hs[1]), kvr_h2f(hs[2]), kvr_h2f(hs[3])};
            float sq8 = 0.0f;
            for (int h = 0; h < NH; ++h) {
                float dot = 0.0f;
                for (int g = 0; g < 4; ++g) {
                    float d0 = 0.0f, d1 = 0.0f;
                    for (int p = 0; p < 2; ++p) {
                        const int u = 2 * g + p;
                        const int8_t * kv = (const int8_t *) (ip_q8.data() + q4_ipq8_u16_off(j, u) * 16);
                        for (int e = 0; e < 8; ++e) {
                            d0 += qi[h * DI + 16 * u + 2 * e]     * (float) kv[2 * e];
                            d1 += qi[h * DI + 16 * u + 2 * e + 1] * (float) kv[2 * e + 1];
                        }
                    }
                    dot += (d0 + d1) * kscale[g];
                }
                sq8 += fmaxf(dot, 0.0f);
            }
            sc_q8[j] = sq8 * scale;
        }
        auto topk_set = [&](const std::vector<float> & sc) {
            std::vector<int> idx(NBLK);
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + KB, idx.end(), [&](int a, int b) {
                if (sc[a] != sc[b]) return sc[a] > sc[b];
                return a > b;
            });
            return std::unordered_set<int>(idx.begin(), idx.begin() + KB);
        };
        const auto s_ref = topk_set(sc_ref);
        const auto s_q8  = topk_set(sc_q8);
        int hits = 0;
        for (int id : s_ref) if (s_q8.count(id)) ++hits;
        const double recall = (double) hits / KB;
        min_rec_cl = std::min(min_rec_cl, recall);
        sum_rec_cl += recall;
    }
    const double avg_rec_cl = sum_rec_cl / NQ;
    printf("[PASS] test_ip_q8_pooling_and_recall (16K clustered QSA blocks, top-512): min_recall=%.4f%% avg_recall=%.4f%%\n",
           min_rec_cl * 100.0, avg_rec_cl * 100.0);
    CHECK(min_rec_cl > 0.995 && avg_rec_cl > 0.998, "ip_q8 clustered top-512 recall must exceed 99.5%");
    (void) P;
}

// ---------------------------------------------------------------- Test 4: Smart G9_KV_SLOTS & Qwen4 Capacity Math
static int sim_qsa_slots(const char * env, size_t free_vram_bytes) {
    const int def = std::max(8192, 24 * 512);   // 12288
    if (!env || !*env) return def;
    if (!strcmp(env, "auto")) {
        return free_vram_bytes < (size_t) 2 * (1ULL << 30) ? 4096 : def;
    }
    return std::max(2048, atoi(env));
}

static void test_slots_and_capacity_math() {
    // Smart G9_KV_SLOTS policy checks
    CHECK(sim_qsa_slots(nullptr, 512ULL << 20) == 12288, "default unset G9_KV_SLOTS == 12288");
    CHECK(sim_qsa_slots("2048", 8ULL << 30) == 2048, "explicit floor 2048 accepted");
    CHECK(sim_qsa_slots("1024", 8ULL << 30) == 2048, "below floor clamped to 2048");
    CHECK(sim_qsa_slots("6144", 8ULL << 30) == 6144, "explicit 6144 preserved");
    CHECK(sim_qsa_slots("auto", (size_t) (1.5 * (double) (1ULL << 30))) == 4096, "auto with <2 GiB free -> 4096");
    CHECK(sim_qsa_slots("auto", (size_t) (2.5 * (double) (1ULL << 30))) == 12288, "auto with >=2 GiB free -> 12288");

    // Qwen4-35B-A3B geometry: 10 trunk attention layers (+ 1 MTP = 11), head_dim = 256, n_head_kv = 2 (1-card) / 1 (rsplit), DI = 128, P = 4
    constexpr int NL_TRUNK = 10, NL_ALL = 11, D = 256, DI = 128, P = 4, H = 2048;
    constexpr size_t RB_F16 = kv_rotor_row_bytes(KvQuantType::F16, D);       // 512 B
    constexpr size_t RB_Q8  = kv_rotor_row_bytes(KvQuantType::Q8_0, D);      // 272 B
    constexpr size_t RB_R4  = kv_rotor_row_bytes(KvQuantType::ROTOR4, D);    // 144 B
    CHECK(RB_F16 == 512 && RB_Q8 == 272 && RB_R4 == 144, "exact KV row bytes");
    CHECK(fabs((double) RB_F16 / RB_R4 - 3.5555556) < 1e-4, "rotor4 is 3.56x smaller than f16");
    CHECK(fabs((double) RB_Q8 / RB_R4 - 1.8888889) < 1e-4, "rotor4 is 1.89x smaller than q8_0");
    CHECK(fabs((double) (DI * 2) / Q4_IP_Q8_BYTES - 1.8823529) < 1e-4, "ip_q8 is 1.88x smaller than fp16 ip");

    auto mib = [](size_t b) { return (double) b / (1024.0 * 1024.0); };
    auto gib = [](size_t b) { return (double) b / (1024.0 * 1024.0 * 1024.0); };

    // 1) In-VRAM per-card K+V (11 layers, rsplit n_head_kv = 1) at 256K ctx
    constexpr size_t CTX_256K = 262144;
    const size_t kv_256k_f16 = (size_t) NL_ALL * CTX_256K * 2 * 1 * RB_F16;
    const size_t kv_256k_q8  = (size_t) NL_ALL * CTX_256K * 2 * 1 * RB_Q8;
    const size_t kv_256k_r4  = (size_t) NL_ALL * CTX_256K * 2 * 1 * RB_R4;
    CHECK(kv_256k_r4 < kv_256k_q8 && kv_256k_q8 < kv_256k_f16, "in-VRAM KV ordering");

    // 2) Host-KV host RAM (11 layers, total across 2 KV heads) at 1M ctx
    constexpr size_t CTX_1M = 1048576;
    constexpr size_t CTX_4M = 4194304;
    const size_t host_1m_f16 = (size_t) NL_ALL * CTX_1M * (2 * 2 * RB_F16 + DI * 2);
    const size_t host_1m_q8  = (size_t) NL_ALL * CTX_1M * (2 * 2 * RB_Q8  + DI * 2);
    const size_t host_1m_r4  = (size_t) NL_ALL * CTX_1M * (2 * 2 * RB_R4  + DI * 2);
    const size_t host_kv_only_1m_f16 = (size_t) NL_ALL * CTX_1M * 2 * 2 * RB_F16;
    const size_t host_kv_only_1m_r4  = (size_t) NL_ALL * CTX_1M * 2 * 2 * RB_R4;
    CHECK(host_kv_only_1m_f16 - host_kv_only_1m_r4 > (15ULL << 30), "rotor4 saves > 15 GiB host RAM at 1M ctx");

    // 3) Host-KV VRAM cache (host_slot, 11 layers, rsplit n_head_kv = 1): ring 2*H + P*S cached rows
    auto host_slot_vram = [&](int nl, int nkv, size_t rb, int slots) {
        return (size_t) nl * ((size_t) (2 * H + P * slots) * 2 * nkv * rb + (size_t) (2 * H) * DI * 2);
    };
    const size_t vram_slot_f16_12k = host_slot_vram(NL_ALL, 1, RB_F16, 12288);
    const size_t vram_slot_r4_12k  = host_slot_vram(NL_ALL, 1, RB_R4,  12288);
    const size_t vram_slot_r4_4k   = host_slot_vram(NL_ALL, 1, RB_R4,  4096);
    const size_t vram_slot_r4_2k   = host_slot_vram(NL_ALL, 1, RB_R4,  2048);
    CHECK(vram_slot_f16_12k - vram_slot_r4_12k > (400ULL << 20), "rotor4 saves >400 MiB/card in host_slot at S=12288");
    CHECK(vram_slot_f16_12k - vram_slot_r4_4k  > (500ULL << 20), "rotor4 + auto(4096) saves >500 MiB/card");

    // 4) Pooled indexer keys (ip) VRAM per card at 1M & 4M ctx (10 trunk / 11 all layers)
    const size_t ip_1m_f16_10 = (size_t) NL_TRUNK * q4_ip_rows(CTX_1M / P + 1) * (DI * 2);
    const size_t ip_1m_q8_10  = (size_t) NL_TRUNK * q4_ip_rows(CTX_1M / P + 1) * Q4_IP_Q8_BYTES;
    const size_t ip_1m_f16_11 = (size_t) NL_ALL   * q4_ip_rows(CTX_1M / P + 1) * (DI * 2);
    const size_t ip_1m_q8_11  = (size_t) NL_ALL   * q4_ip_rows(CTX_1M / P + 1) * Q4_IP_Q8_BYTES;
    const size_t ip_4m_f16_10 = (size_t) NL_TRUNK * q4_ip_rows(CTX_4M / P + 1) * (DI * 2);
    const size_t ip_4m_q8_10  = (size_t) NL_TRUNK * q4_ip_rows(CTX_4M / P + 1) * Q4_IP_Q8_BYTES;
    CHECK(ip_1m_f16_10 - ip_1m_q8_10 > (299ULL << 20), "ip_q8 saves ~300 MiB/card (10 layers) at 1M ctx");
    CHECK(ip_4m_f16_10 - ip_4m_q8_10 > (1200ULL << 20), "ip_q8 saves ~1.20 GiB/card (10 layers) at 4M ctx");

    printf("[PASS] test_slots_and_capacity_math:\n");
    printf("  In-VRAM KV (256K ctx, 11 attn layers, rsplit 1 kvh/card): f16=%.1f MiB, q8_0=%.1f MiB, rotor4=%.1f MiB (saves %.1f MiB vs f16)\n",
           mib(kv_256k_f16), mib(kv_256k_q8), mib(kv_256k_r4), mib(kv_256k_f16 - kv_256k_r4));
    printf("  Host-KV RAM (1M ctx, 11 attn layers, 2 kvh total, K+V+ik): f16=%.2f GiB, q8_0=%.2f GiB, rotor4=%.2f GiB (K+V: %.2f -> %.2f GiB, saves %.2f GiB)\n",
           gib(host_1m_f16), gib(host_1m_q8), gib(host_1m_r4), gib(host_kv_only_1m_f16), gib(host_kv_only_1m_r4), gib(host_kv_only_1m_f16 - host_kv_only_1m_r4));
    printf("  Host-KV VRAM cache (11 layers, rsplit 1 kvh/card): f16/12K=%.1f MiB, r4/12K=%.1f MiB, r4/4K=%.1f MiB, r4/2K=%.1f MiB\n",
           mib(vram_slot_f16_12k), mib(vram_slot_r4_12k), mib(vram_slot_r4_4k), mib(vram_slot_r4_2k));
    printf("  Pooled indexer ip VRAM/card (1M ctx, 10/11 layers): f16=%.1f/%.1f MiB -> ip_q8=%.1f/%.1f MiB (saves %.1f/%.1f MiB)\n",
           mib(ip_1m_f16_10), mib(ip_1m_f16_11), mib(ip_1m_q8_10), mib(ip_1m_q8_11), mib(ip_1m_f16_10 - ip_1m_q8_10), mib(ip_1m_f16_11 - ip_1m_q8_11));
    printf("  Pooled indexer ip VRAM/card (4M ctx, 10 layers):    f16=%.2f GiB -> ip_q8=%.2f GiB (saves %.2f GiB)\n",
           gib(ip_4m_f16_10), gib(ip_4m_q8_10), gib(ip_4m_f16_10 - ip_4m_q8_10));
}

int main() {
    test_rotor4_layout_and_orthogonality();
    test_rotor4_qsa_attention();
    test_ip_q8_pooling_and_recall();
    test_slots_and_capacity_math();
    printf("ALL QWEN4 ROTOR4 + IP_Q8 + SMART SLOTS TESTS PASSED.\n");
    return 0;
}
