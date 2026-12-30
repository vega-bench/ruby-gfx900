#include "repack.h"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <cstring>
#include <omp.h>
#include <cmath>
#include <cstdlib>

namespace g9 {

bool v4_supported(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ1_M: case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_MXFP4: case GGML_TYPE_NVFP4: case GGML_TYPE_Q1_0: case GGML_TYPE_Q2_0:
        case GGML_TYPE_BF16: case GGML_TYPE_F16: case GGML_TYPE_F32:
            return true;
        default:
            return false;
    }
}

V4Layout v4_layout(ggml_type t, int64_t K, int64_t N, int64_t n_mat) {
    if (!v4_supported(t)) throw std::runtime_error(std::string("v4: unsupported type ") + ggml_type_name(t));
    V4Layout L;
    L.type = t; L.K = K; L.N = N; L.n_mat = n_mat;
    L.blck = (int) ggml_blck_size(t);
    L.bs = (int) ggml_type_size(t);
    if (K % L.blck) throw std::runtime_error("v4: K not a multiple of the block size");
    const int64_t nb = K / L.blck;
    if (L.blck == 1) {
        // float types: 32 words per superblock
        L.g = 128 / L.bs;
    } else {
        L.g = 1;
        while ((L.g * L.bs) % 4) L.g *= 2;
    }
    L.W = L.g * L.bs / 4;
    L.nsb_full = nb / L.g;
    L.rem = (int) (nb % L.g);
    L.W_tail = (L.rem * L.bs + 3) / 4;
    L.n_rg = (N + 63) / 64;
    L.rg_bytes = ((size_t) L.nsb_full * L.W + L.W_tail) * 256;
    L.mat_bytes = (size_t) L.n_rg * L.rg_bytes;
    L.bytes = L.mat_bytes * n_mat;
    return L;
}

V4Layout row_layout(ggml_type t, int64_t K, int64_t N, int64_t n_mat) {
    V4Layout L = v4_layout(t, K, N, n_mat);   // keeps the block fields (n_rg etc.) for callers that size by them
    L.row = true;
    L.row_bytes = (size_t) (K / L.blck) * L.bs;
    L.rg_bytes = 0;
    L.mat_bytes = L.row_bytes * N;
    L.bytes = L.mat_bytes * n_mat;
    return L;
}

ggml_type gdn_ab_raw(ggml_type t, const std::string & name, int64_t N, int64_t n_mat, bool f32) {
    if (N > 64 || n_mat != 1 || (t == GGML_TYPE_Q8_0 && !f32) || getenv("G9_NO_FUSE")) return GGML_TYPE_COUNT;
    if (name.find("ssm_alpha") == std::string::npos && name.find("ssm_beta") == std::string::npos) return GGML_TYPE_COUNT;
    return t == GGML_TYPE_BF16 && !f32 ? GGML_TYPE_BF16 : GGML_TYPE_F32;
}

bool r4_type(ggml_type t) { return t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S || t == GGML_TYPE_IQ2_XXS || t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_IQ2_S; }
static int r4_kind(ggml_type t) {
    switch (t) { case GGML_TYPE_IQ3_XXS: return 1; case GGML_TYPE_IQ3_S: return 2; case GGML_TYPE_IQ2_XXS: return 3;
                 case GGML_TYPE_IQ2_XS: return 4; case GGML_TYPE_IQ2_S: return 5; default: return 0; }
}
static int r4_bs(int kind) { return kind >= 4 ? 144 : 136; }

V4Layout row4_layout(ggml_type t, int64_t K, int64_t N, int64_t n_mat) {
    if (!r4_type(t) || K % 256) throw std::runtime_error("r4: IQ3_XXS / IQ3_S rows of whole super-blocks only");
    V4Layout L = row_layout(t, K, N, n_mat);
    L.r4 = r4_kind(t);
    L.row_bytes = (size_t) (K / 256) * r4_bs(L.r4);
    L.mat_bytes = L.row_bytes * N;
    L.bytes = L.mat_bytes * n_mat;
    return L;
}

// one 256-weight super-block -> R4 (throws if a value is not exactly db m, m one of the kind's magnitudes)
static void r4_block(int kind, const uint8_t * b, uint8_t * o, const ggml_type_traits * tr) {
    static const int MX[8] = {4, 12, 20, 28, 36, 44, 52, 62}, MS[8] = {1, 3, 5, 7, 9, 11, 13, 15}, M2[8] = {8, 25, 43, -1, -1, -1, -1, -1};
    const int * M = kind == 1 ? MX : kind == 2 ? MS : M2;
    const bool H = kind >= 4;   // a scale a 16 weights
    const int QO = H ? 16 : 8, BS = H ? 144 : 136;
    float y[256];
    tr->to_float(b, y, 256);
    uint16_t dh; memcpy(&dh, b, 2);
    const float d = ggml_fp16_to_fp32(dh);
    uint64_t sc = 0;
    memset(o, 0, BS);
    memcpy(o, &dh, 2);
    for (int c = 0; c < 8; ++c) {
        int s[2];
        if (kind == 1) { uint32_t a; memcpy(&a, b + 2 + 64 + 4 * c, 4); s[0] = s[1] = (int) (a >> 28); }   // IQ3_XXS
        else if (kind == 2) s[0] = s[1] = (b[106 + c / 2] >> (4 * (c & 1))) & 15;                         // IQ3_S
        else if (kind == 3) { uint32_t a; memcpy(&a, b + 2 + 8 * c + 4, 4); s[0] = s[1] = (int) (a >> 28); } // IQ2_XXS
        else { const uint8_t sb = b[(kind == 4 ? 66 : 74) + c]; s[0] = sb & 15; s[1] = sb >> 4; }             // IQ2_XS / IQ2_S
        if (H) sc |= (uint64_t) s[0] << (8 * c) | (uint64_t) s[1] << (8 * c + 4);
        else   sc |= (uint64_t) s[0] << (4 * c);
        for (int j = 0; j < 32; ++j) {
            const int sh = s[j >> 4];
            const float db = kind == 1 ? d * (0.5f + (float) sh) * 0.5f      // as dequantize_row_iq3_xxs
                           : kind == 2 ? d * (float) (1 + 2 * sh)            // as dequantize_row_iq3_s
                           :             d * (0.5f + (float) sh) * 0.25f;    // as dequantize_row_iq2_*
            const float v = y[32 * c + j];
            int code = 0;
            if (db != 0.0f) {
                const int q = (int) lrintf(v / db), a = q < 0 ? -q : q;
                int mi = -1;
                for (int k = 0; k < 8; ++k) if (M[k] == a) mi = k;
                if (mi < 0 || db * (float) q != v) throw std::runtime_error("r4: value off the grid");
                code = (q < 0 ? 8 : 0) | mi;
            } else if (v != 0.0f) throw std::runtime_error("r4: zero scale with a non-zero value");
            o[QO + 16 * c + (j & 15)] |= (uint8_t) (code << (j < 16 ? 0 : 4));
        }
    }
    memcpy(o + 4, &sc, H ? 8 : 4);
}

// R11 changes only the contents of a lane's v4 words. Each group of 32
// codes is stored independently, in the order consumed by eight dot4s.
// All arithmetic below is four byte positions in parallel, little endian.
static inline uint32_t r11_rd(const uint8_t * p) {
    uint32_t x;
    memcpy(&x, p, 4);
    return x;
}

template <bool Q5>
static inline void r11_q45(const uint8_t * b, uint32_t * w) {
    w[0] = r11_rd(b);   // unmodified d, dmin
    w[1] = w[2] = w[3] = 0;
    const uint8_t * s = b + 4;
    for (int i = 0; i < 8; ++i) {
        const unsigned sc = i < 4 ? s[i] & 63 : (s[i + 4] & 15) | ((s[i - 4] >> 6) << 4);
        const unsigned mn = i < 4 ? s[i + 4] & 63 : (s[i + 4] >> 4) | ((s[i] >> 6) << 4);
        const uint32_t sm = sc | (mn << 6);
        const int word = 1 + (12 * i) / 32, shift = (12 * i) % 32;
        w[word] |= sm << shift;
        if (shift > 20) w[word + 1] |= sm >> (32 - shift);

        const uint8_t * qs = b + (Q5 ? 48 : 16) + 32 * (i / 2);
        auto q = [&](int k) {
            uint32_t x = (r11_rd(qs + 4 * k) >> (4 * (i & 1))) & 0x0f0f0f0fu;
            if constexpr (Q5) x |= ((r11_rd(b + 16 + 4 * k) >> i) & 0x01010101u) << 4;
            return x;
        };
        uint32_t * p = w + 4 + i * (Q5 ? 5 : 4);
        if constexpr (Q5) {
            // Five low-5-bit codes. F, G and H share the upper three bits.
            const uint32_t f = q(5), g = q(6), h = q(7);
            p[0] = q(0) | ((f & 0x07070707u) << 5);
            p[1] = q(1) | ((g & 0x07070707u) << 5);
            p[2] = q(2) | ((h & 0x07070707u) << 5);
            p[3] = q(3) | ((f & 0x18181818u) << 2) | ((h & 0x08080808u) << 4);
            p[4] = q(4) | ((g & 0x18181818u) << 2) | ((h & 0x10101010u) << 3);
        } else {
            for (int k = 0; k < 4; ++k) p[k] = q(k) | (q(k + 4) << 4);
        }
    }
}

static inline void r11_q6_pair(const uint8_t * src, uint32_t * w) {
    for (int z = 0; z < 2; ++z) {
        const uint8_t * b = src + 210 * z;
        uint32_t * v = w + 53 * z;
        memcpy(v + 48, b + 192, 16);   // signed scales in original order
        memcpy((uint8_t *) (w + 52) + 2 * z, b + 208, 2);   // d0, d1
        for (int i = 0; i < 8; ++i) {
            const uint8_t * ql = b + 64 * (i / 4) + 32 * (i & 1);
            const uint8_t * qh = b + 128 + 32 * (i / 4);
            auto q = [&](int k) {
                return ((r11_rd(ql + 4 * k) >> (4 * ((i >> 1) & 1))) & 0x0f0f0f0fu)
                     | (((r11_rd(qh + 4 * k) >> (2 * (i & 3))) & 0x03030303u) << 4);
            };
            for (int h = 0; h < 2; ++h) {
                uint32_t * p = v + 6 * i + 3 * h;
                const uint32_t d = q(4 * h + 3);
                p[0] = q(4 * h)     | ((d & 0x03030303u) << 6);
                p[1] = q(4 * h + 1) | ((d & 0x0c0c0c0cu) << 4);
                p[2] = q(4 * h + 2) | ((d & 0x30303030u) << 2);
            }
        }
    }
}

template <int W>
static void r11_pack(const V4Layout & L, const uint8_t * src, uint8_t * dst) {
    if (L.row || L.rem || L.blck != 256 || L.W != W || L.g != (W == 105 ? 2 : 1))
        throw std::runtime_error("R11: expected full K-quant superblocks");
    const size_t rb = (size_t) L.nsb_full * W * 4;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int64_t m = 0; m < L.n_mat; ++m) {
        for (int64_t rg = 0; rg < L.n_rg; ++rg) {
            const uint8_t * rows = src + ((size_t) m * L.N + rg * 64) * rb;
            uint8_t * group = dst + (size_t) m * L.mat_bytes + (size_t) rg * L.rg_bytes;
            if ((rg + 1) * 64 > L.N) memset(group, 0, L.rg_bytes);
            for (int64_t j = 0; j < L.nsb_full; ++j) {
                uint8_t * sb = group + (size_t) j * W * 256;
                for (int l = 0; l < 64 && rg * 64 + l < L.N; ++l) {
                    const uint8_t * b = rows + l * rb + j * W * 4;
                    uint32_t w[W];
                    if constexpr (W == 105) r11_q6_pair(b, w);
                    else r11_q45<W == 44>(b, w);
                    // v4_word_offset, one 16-byte quad at a time, then the Q6 tail.
                    for (int q = 0; q < W / 4; ++q) memcpy(sb + q * 1024 + l * 16, w + q * 4, 16);
                    if constexpr (W == 105) memcpy(sb + 26 * 1024 + l * 4, w + 104, 4);
                }
            }
        }
    }
}

void v4_pack(const V4Layout & L, const uint8_t * src, uint8_t * dst) {
    if (L.r11) {
        switch (L.type) {
            case GGML_TYPE_Q4_K: return r11_pack<36>(L, src, dst);
            case GGML_TYPE_Q5_K: return r11_pack<44>(L, src, dst);
            case GGML_TYPE_Q6_K: return r11_pack<105>(L, src, dst);
            default: throw std::runtime_error("R11: unsupported weight type");
        }
    }
    if (L.row && L.r4) {
        const ggml_type_traits * tr = ggml_get_type_traits(L.type);
        const size_t rb = (size_t) (L.K / L.blck) * L.bs;
        const int64_t nsb = L.K / 256, rows = L.N * L.n_mat;
        #pragma omp parallel for schedule(static)
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t i = 0; i < nsb; ++i) r4_block(L.r4, src + r * rb + i * L.bs, dst + r * L.row_bytes + i * r4_bs(L.r4), tr);
        return;
    }
    if (L.row) { memcpy(dst, src, L.bytes); return; }
    const size_t rb = (size_t) (L.K / L.blck) * L.bs;   // ggml_row_size
    // every word of a full row group is overwritten below (including the odd tail bytes when rb % 4 != 0):
    // only the missing rows of the last group need zeros
    if (L.N % 64)
        for (int64_t m = 0; m < L.n_mat; ++m) memset(dst + (size_t) m * L.mat_bytes + (size_t) (L.n_rg - 1) * L.rg_bytes, 0, L.rg_bytes);
    #pragma omp parallel for collapse(2) schedule(static)
    for (int64_t m = 0; m < L.n_mat; ++m) {
        for (int64_t r = 0; r < L.N; ++r) {
            const uint8_t * row = src + ((size_t) m * L.N + r) * rb;
            uint8_t * mat = dst + (size_t) m * L.mat_bytes;
            for (int64_t j = 0; j < L.nsb(); ++j)
                for (int w = 0; w < L.words(j); ++w) {
                    const size_t o = ((size_t) j * L.W + w) * 4;
                    if (o + 4 <= rb) memcpy(mat + v4_word_offset(L, r, j, w), row + o, 4);
                    else {
                        uint32_t z = 0;
                        if (o < rb) memcpy(&z, row + o, rb - o);
                        memcpy(mat + v4_word_offset(L, r, j, w), &z, 4);
                    }
                }
        }
    }
}

std::vector<PackPiece> v4_pieces(const V4Layout & L, size_t limit) {
    std::vector<PackPiece> r;
    const size_t rb = (size_t) (L.K / L.blck) * L.bs, unit = L.row ? L.row_bytes : L.rg_bytes;   // file bytes a row; packed bytes a row (group)
    if (L.r11 || L.bytes <= limit || !unit) { r.push_back({L, 0, 0}); return r; }
    auto add = [&](int64_t m, int64_t nm, int64_t row, int64_t n) {
        PackPiece p{L, ((size_t) m * L.N + row) * rb, (size_t) m * L.mat_bytes + (size_t) (L.row ? row : row / 64) * unit};
        p.L.n_mat = nm; p.L.N = n; p.L.n_rg = (n + 63) / 64;
        p.L.mat_bytes = (size_t) (L.row ? n : p.L.n_rg) * unit;
        p.L.bytes = p.L.mat_bytes * nm;
        r.push_back(p);
    };
    if (L.n_mat > 1) {
        const int64_t k = std::max<int64_t>(1, (int64_t) (limit / L.mat_bytes));
        for (int64_t m = 0; m < L.n_mat; m += k) add(m, std::min(k, L.n_mat - m), 0, L.N);
    } else {
        const int64_t k = std::max<int64_t>(1, (int64_t) (limit / unit)) * (L.row ? 1 : 64);
        for (int64_t n = 0; n < L.N; n += k) add(0, 1, n, std::min(k, L.N - n));
    }
    return r;
}

void v4_unpack(const V4Layout & L, const uint8_t * src, uint8_t * dst) {
    if (L.r11) throw std::runtime_error("R11: no unpack");
    if (L.r4) throw std::runtime_error("r4: no unpack");
    if (L.row) { memcpy(dst, src, L.bytes); return; }
    const size_t rb = (size_t) (L.K / L.blck) * L.bs;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int64_t m = 0; m < L.n_mat; ++m) {
        for (int64_t r = 0; r < L.N; ++r) {
            uint8_t * row = dst + ((size_t) m * L.N + r) * rb;
            const uint8_t * mat = src + (size_t) m * L.mat_bytes;
            for (int64_t j = 0; j < L.nsb(); ++j)
                for (int w = 0; w < L.words(j); ++w) {
                    const size_t o = ((size_t) j * L.W + w) * 4;
                    memcpy(row + o, mat + v4_word_offset(L, r, j, w), o + 4 <= rb ? 4 : rb - o);
                }
        }
    }
}

} // namespace g9
