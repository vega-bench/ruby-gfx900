// Selected attention of a prompt group (included by qwen4_qsa.inc after k_attn_sel): k_qs_e (scores and each chunk softmax) ->
// k_qs_w (the chunk weights and the denominator) -> k_qs_v (values and the gate), in place of k_attn_sel + k_attn_combine.
// The same products, sums and order, so the same bits. Two things differ: the 65 x 256 partial values a head and query
// never go out to VRAM and back, and what a wave shares (queries, softmax values) comes through scalar loads as SGPR
// operands, where k_attn_sel read one LDS word a product and was bound by that. No LDS, no barriers.
// Isolated (1024 queries over 12K rows, contract off): 23.5 -> 10.7 ms. f16 KV only.
#define QS_CAS __attribute__((address_space(4)))   // constant memory: uniform reads become scalar loads
#define QS_KEYS 2112   // 33 waves of 64 keys (the list has 2080 cells)
#define QS_LDC 66      // chunks a row in ml
#define QS_LDW 66      // w[65], den
#define QS_ROW (QS_KEYS + 2 * QS_LDC + QS_LDW)   // floats of scratch a (query, head) row
typedef float qs_f8 __attribute__((ext_vector_type(8)));
typedef float qs_f16 __attribute__((ext_vector_type(16)));
typedef float qs_f4 __attribute__((ext_vector_type(4)));
// ml: [q][row h][chunk](m, l). e: [q][row h][key]
template <int BW>
__global__ void __launch_bounds__(64 * BW) k_qs_e(const float * __restrict__ q, const uint8_t * __restrict__ K, const int * __restrict__ sel, int ldsel, int KB,
        const int * __restrict__ map, int hcb, int Wb, float * __restrict__ eo, float * __restrict__ ml, int nkv, int nh, float scale) {
    constexpr int G = 8, HD = 256, RB = 512;
    const int wv = blockIdx.x * BW + threadIdx.x / 64, l = threadIdx.x % 64, kvh = blockIdx.y, qq = blockIdx.z;
    if (wv >= QS_KEYS / 64) return;
    const int * ls = sel + (int64_t) qq * ldsel;
    const int c = wv * 64 + l, en = c >> 2, r = c & 3, nf = ls[KB];
    int id = -1;
    if (en < nf) id = ls[en];
    else if (en == nf && r < ls[KB + 2]) id = ls[KB + 1];
    const int pr = id < 0 ? -1 : (!map ? id : id >= hcb ? id % Wb : Wb + map[id]) * 4 + r;
    const uint4 * kr = (const uint4 *) (K + (int64_t) max(pr, 0) * ((int64_t) nkv * RB) + kvh * RB);
    const QS_CAS float * qp = (const QS_CAS float *) (q + ((int64_t) qq * nh + kvh * G) * HD);
    float s1[G], s2[G], s[G], last = 0.0f;
    uint4 kw[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) kw[u] = kr[8 * u];
    // a head's 32 values of part p (SGPRs) are asked for while the batch before is summed: the empty asm ties the order
    qs_f8 y[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) y[u] = *(const QS_CAS qs_f8 *) (qp + 64 * u);
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        uint4 kn[4];
        float2 f[16];
#pragma unroll
        for (int u = 0; u < 4; ++u) { const __half2 * h2 = (const __half2 *) &kw[u];
#pragma unroll
            for (int e = 0; e < 4; ++e) f[4 * u + e] = __half22float2(h2[e]); }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            float a = 0.0f;
            qs_f8 yn[4];
#pragma unroll
            for (int u = 0; u < 4; ++u)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    a += y[u][2 * e] * f[4 * u + e].x + y[u][2 * e + 1] * f[4 * u + e].y;
                    if (u == 0 && e == 0) {
                        const int j = p * 8 + h + 1;
                        if (j < 64) { asm volatile("" : "+s"(qp), "+v"(a), "+v"(last));
#pragma unroll
                            for (int w = 0; w < 4; ++w) yn[w] = *(const QS_CAS qs_f8 *) (qp + (j % 8) * HD + 8 * (j / 8 + 8 * w)); }
                        if (h == 2 && p < 7) { asm volatile("" : "+v"(kr), "+v"(a), "+v"(last));
#pragma unroll
                            for (int w = 0; w < 4; ++w) kn[w] = kr[p + 1 + 8 * w]; }
                    }
                }
            asm volatile("" : "+v"(a), "+s"(qp));
            last = a;
            // the shuffle tree over the 8 parts
            if (p & 1) { a = s1[h] + a; if (p & 2) { a = s2[h] + a; if (p & 4) a = s[h] + a; s[h] = a; } else s2[h] = a; } else s1[h] = a;
#pragma unroll
            for (int u = 0; u < 4; ++u) y[u] = yn[u];
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) kw[u] = kn[u];
    }
    const int k = l & 31, ch = c >> 5;
    const int64_t r0 = (int64_t) qq * nh + kvh * G;
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float x = pr >= 0 ? s[h] * scale : -INFINITY;
        float mx = x;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
        const float e = x == -INFINITY ? 0.0f : expf(x - mx);
        float sum = e;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
        eo[(r0 + h) * QS_KEYS + c] = e;
        if (k == 0) { float * m = ml + ((r0 + h) * QS_LDC + ch) * 2; m[0] = mx; m[1] = sum; }
    }
}
// a row: M = max m_c, w_c = exp(m_c - M), den = the pairwise tree over 128 (lane c: chunks c and c + 64)
__global__ void __launch_bounds__(64) k_qs_w(const float * __restrict__ ml, float * __restrict__ wd) {
    const int c = threadIdx.x; const int64_t r = blockIdx.x;
    const float * m = ml + r * QS_LDC * 2;
    const float ma = m[2 * c], la = m[2 * c + 1], mb = c == 0 ? m[128] : -INFINITY, lb = c == 0 ? m[129] : 0.0f;
    float M = fmaxf(ma, mb);
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor(M, o, 64));
    const float wa = ma == -INFINITY ? 0.0f : expf(ma - M), wb = mb == -INFINITY ? 0.0f : expf(mb - M);
    float v = (ma == -INFINITY ? 0.0f : wa * la) + (mb == -INFINITY ? 0.0f : wb * lb);
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    float * w = wd + r * QS_LDW;
    w[c] = wa;
    if (c == 0) { w[64] = wb; w[65] = v; }
}
// wave: 64 dims (quarter) of the 8 query heads of (kv head, query)
template <int BW>
__global__ void __launch_bounds__(64 * BW) k_qs_v(const uint8_t * __restrict__ V, const int * __restrict__ sel, int ldsel, int KB, const int * __restrict__ map,
        int hcb, int Wb, const float * __restrict__ ei, const float * __restrict__ wd, const float * __restrict__ gate, float * __restrict__ out, int nkv, int nh) {
    constexpr int G = 8, HD = 256, RB = 512;
    const int qd = blockIdx.x * BW + threadIdx.x / 64, l = threadIdx.x % 64, kvh = blockIdx.y, qq = blockIdx.z, d = qd * 64 + l;
    const QS_CAS int * ls = (const QS_CAS int *) (sel + (int64_t) qq * ldsel);
    const int64_t r0 = (int64_t) qq * nh + kvh * G, rs = (int64_t) nkv * RB;
    const QS_CAS float * ep = (const QS_CAS float *) (ei + r0 * QS_KEYS), * wp = (const QS_CAS float *) (wd + r0 * QS_LDW);
    const uint8_t * vb = V + kvh * RB + qd * 128;
    const int nf = ls[KB], tail = ls[KB + 2], idt = ls[KB + 1], nch = (nf * 4 + tail + 31) / 32;
    float n[G];
#pragma unroll
    for (int h = 0; h < G; ++h) n[h] = 0.0f;
    for (int g = 0; g < 16 && g < nch; ++g) {
        float num[G];
#pragma unroll
        for (int h = 0; h < G; ++h) num[h] = 0.0f;
        for (int c = g; c < nch; c += 16) {
            __half vh[32];
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const int en = c * 8 + b;
                int id = en < nf ? ls[min(en, KB - 1)] : idt;
                const bool ok = en < nf || (en == nf && tail > 0);
                if (map) id = id >= hcb ? id % Wb : Wb + ((const QS_CAS int *) map)[ok ? id : 0];
                const __half * vr = (const __half *) (vb + (ok ? (int64_t) id * 4 : 0) * rs);
#pragma unroll
                for (int r = 0; r < 4; ++r) vh[4 * b + r] = vr[r * (rs / 2) + l];
            }
#pragma unroll
            for (int h0 = 0; h0 < G; h0 += 2) {
                qs_f16 y[2][2];
#pragma unroll
                for (int j = 0; j < 2; ++j) { y[j][0] = *(const QS_CAS qs_f16 *) (ep + (h0 + j) * QS_KEYS + c * 32); y[j][1] = *(const QS_CAS qs_f16 *) (ep + (h0 + j) * QS_KEYS + c * 32 + 16); }
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float a = 0.0f;
#pragma unroll
                    for (int k = 0; k < 32; ++k) a += y[j][k / 16][k % 16] * __half2float(vh[k]);
                    num[h0 + j] += wp[(h0 + j) * QS_LDW + c] * a;
                }
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) n[h] += num[h];
    }
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const int64_t i = (r0 + h) * HD + d;
        out[i] = (n[h] / wp[h * QS_LDW + 65]) * (1.0f / (1.0f + expf(-gate[i])));
    }
}

// G9_PF_ATT (default 1, as upstream ac293c6; wave 10 on two MI25s: pp4096 +1.6 %, pp16384 +3.5 %): k_qs_e2 / k_qs_v2 in place of k_qs_e<11> /
// k_qs_v<4>. The same products, sums and order, so the same bits (with qwen35.hip's -ffp-contract=off on gfx900); only the
// order of the loads and which lane does what differ. Floating point only: no dot4 anywhere here.
// k_qs_e2: a lane holds one key as k_qs_e does, but reads its row a 64-byte line at a time (four 16-byte loads in a row, so
// the L1 holds the line between them), where k_qs_e read 16 bytes of each of four lines a part and came back to them a part
// later, by when the L1 had dropped them: each line came from L2 four times. Line 2u + ph holds quarter u of parts 4 ph ..
// 4 ph + 3, so the four parts' sums run side by side (a[part][head], each still over u then e), the next line in flight;
// the tree over the 8 parts is k_qs_e's: ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7)). One wave a block.
template <int BW>
__global__ void __launch_bounds__(64 * BW) k_qs_e2(const float * __restrict__ q, const uint8_t * __restrict__ K, const int * __restrict__ sel, int ldsel, int KB,
        const int * __restrict__ map, int hcb, int Wb, float * __restrict__ eo, float * __restrict__ ml, int nkv, int nh, float scale) {
    constexpr int G = 8, HD = 256, RB = 512;
    const int wv = blockIdx.x * BW + threadIdx.x / 64, l = threadIdx.x % 64, kvh = blockIdx.y, qq = blockIdx.z;
    if (wv >= QS_KEYS / 64) return;
    const int * ls = sel + (int64_t) qq * ldsel;
    const int c = wv * 64 + l, en = c >> 2, r = c & 3, nf = ls[KB];
    int id = -1;
    if (en < nf) id = ls[en];
    else if (en == nf && r < ls[KB + 2]) id = ls[KB + 1];
    const int pr = id < 0 ? -1 : (!map ? id : id >= hcb ? id % Wb : Wb + map[id]) * 4 + r;
    const uint4 * kr = (const uint4 *) (K + (int64_t) max(pr, 0) * ((int64_t) nkv * RB) + kvh * RB);
    const QS_CAS float * qp = (const QS_CAS float *) (q + ((int64_t) qq * nh + kvh * G) * HD);
    float s[G], a[4][G];
    uint4 kw[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) kw[e] = kr[e];   // line 0
#pragma unroll 1
    for (int st = 0; st < 8; ++st) {   // line 2 u + ph, st = 4 ph + u
        const int ph = st >> 2, u = st & 3;
        if (u == 0) {
#pragma unroll
            for (int e = 0; e < 4; ++e)
#pragma unroll
                for (int h = 0; h < G; ++h) a[e][h] = 0.0f;
        }
        float2 f[16];   // f[4 e + i]: dims 64 u + 32 ph + 8 e + 2 i, + 1 (part 4 ph + e)
#pragma unroll
        for (int e = 0; e < 4; ++e) { const __half2 * h2 = (const __half2 *) &kw[e];
#pragma unroll
            for (int i = 0; i < 4; ++i) f[4 * e + i] = __half22float2(h2[i]); }
        if (st < 7) {   // the next line: 2 (u + 1) + ph, or line 1 after line 6
            const int ln = u < 3 ? 2 * (u + 1) + ph : 1;
            asm volatile("" : "+v"(kr));
#pragma unroll
            for (int e = 0; e < 4; ++e) kw[e] = kr[4 * ln + e];
        }
        const QS_CAS float * qs = qp + 64 * u + 32 * ph;
        qs_f8 y[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) y[e] = *(const QS_CAS qs_f8 *) (qs + 8 * e);
#pragma unroll
        for (int h = 0; h < G; ++h) {
            qs_f8 yn[4];
#pragma unroll
            for (int e = 0; e < 4; ++e)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    a[e][h] += y[e][2 * i] * f[4 * e + i].x + y[e][2 * i + 1] * f[4 * e + i].y;
                    if (e == 0 && i == 0 && h + 1 < G) { asm volatile("" : "+s"(qs), "+v"(a[0][h]));
#pragma unroll
                        for (int w = 0; w < 4; ++w) yn[w] = *(const QS_CAS qs_f8 *) (qs + (h + 1) * HD + 8 * w); }
                }
            asm volatile("" : "+v"(a[3][h]), "+s"(qs));
            if (h + 1 < G) {
#pragma unroll
                for (int w = 0; w < 4; ++w) y[w] = yn[w];
            }
        }
        if (u == 3) {
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float t = (a[0][h] + a[1][h]) + (a[2][h] + a[3][h]);
                s[h] = ph == 0 ? t : s[h] + t;
            }
        }
    }
    const int k = l & 31, ch = c >> 5;
    const int64_t r0 = (int64_t) qq * nh + kvh * G;
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float x = pr >= 0 ? s[h] * scale : -INFINITY;
        float mx = x;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
        const float e = x == -INFINITY ? 0.0f : expf(x - mx);
        float sum = e;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
        eo[(r0 + h) * QS_KEYS + c] = e;
        if (k == 0) { float * m = ml + ((r0 + h) * QS_LDC + ch) * 2; m[0] = mx; m[1] = sum; }
    }
}
// k_qs_v2: k_qs_v with a lane on 2 dims (a wave 128 dims; half2 loads, so half the loads and address math a product), the
// next entry's 4 keys in flight while these 4 are summed. The same sums in the same order: a chunk's 32 keys in turn, the
// chunks c = g, g + 16, .. into num, the 16 g into n.
template <int BW>
__global__ void __launch_bounds__(64 * BW) k_qs_v2(const uint8_t * __restrict__ V, const int * __restrict__ sel, int ldsel, int KB, const int * __restrict__ map,
        int hcb, int Wb, const float * __restrict__ ei, const float * __restrict__ wd, const float * __restrict__ gate, float * __restrict__ out, int nkv, int nh) {
    constexpr int G = 8, HD = 256, RB = 512;
    const int qd = blockIdx.x * BW + threadIdx.x / 64, l = threadIdx.x % 64, kvh = blockIdx.y, qq = blockIdx.z, d = qd * 128 + 2 * l;
    const QS_CAS int * ls = (const QS_CAS int *) (sel + (int64_t) qq * ldsel);
    const int64_t r0 = (int64_t) qq * nh + kvh * G, rs = (int64_t) nkv * RB;
    const QS_CAS float * ep = (const QS_CAS float *) (ei + r0 * QS_KEYS), * wp = (const QS_CAS float *) (wd + r0 * QS_LDW);
    const uint8_t * vb = V + kvh * RB + qd * 256 + 4 * l;
    const int nf = ls[KB], tail = ls[KB + 2], idt = ls[KB + 1], nch = (nf * 4 + tail + 31) / 32, ng = min(16, nch);
    auto load = [&](int en, __half2 (&v)[4]) {   // the 4 keys of entry en
        int id = en < nf ? ls[min(en, KB - 1)] : idt;
        const bool ok = en < nf || (en == nf && tail > 0);
        if (map) id = id >= hcb ? id % Wb : Wb + ((const QS_CAS int *) map)[ok ? id : 0];
        const __half2 * vr = (const __half2 *) (vb + (ok ? (int64_t) id * 4 : 0) * rs);
#pragma unroll
        for (int r = 0; r < 4; ++r) v[r] = vr[r * (rs / 4)];
    };
    float n[G][2];
#pragma unroll
    for (int h = 0; h < G; ++h) n[h][0] = n[h][1] = 0.0f;
    __half2 cur[4], nxt[4];
    if (ng > 0) load(0, cur);
    for (int g = 0; g < ng; ++g) {
        float num[G][2];
#pragma unroll
        for (int h = 0; h < G; ++h) num[h][0] = num[h][1] = 0.0f;
        for (int c = g; c < nch; c += 16) {
            float a[G][2];
#pragma unroll
            for (int h = 0; h < G; ++h) a[h][0] = a[h][1] = 0.0f;
#pragma unroll 2
            for (int b = 0; b < 8; ++b) {   // entry c * 8 + b: keys 4 b .. 4 b + 3 of the chunk
                // the next entry: the rest of this chunk, chunk c + 16, or the next g's first chunk (g + 1)
                const int cn = b < 7 ? c : c + 16 < nch ? c + 16 : g + 1, bn = b < 7 ? b + 1 : 0;
                if (cn < nch && (b < 7 || c + 16 < nch || g + 1 < ng)) load(cn * 8 + bn, nxt);
#pragma unroll
                for (int h0 = 0; h0 < G; h0 += 2) {
                    qs_f4 y[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) y[j] = *(const QS_CAS qs_f4 *) (ep + (h0 + j) * QS_KEYS + c * 32 + b * 4);
#pragma unroll
                    for (int j = 0; j < 2; ++j)
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const float2 f = __half22float2(cur[k]);
                            const float yk = y[j][k];
                            a[h0 + j][0] += yk * f.x;
                            a[h0 + j][1] += yk * f.y;
                        }
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) cur[k] = nxt[k];
            }
#pragma unroll
            for (int h = 0; h < G; ++h) {
                num[h][0] += wp[h * QS_LDW + c] * a[h][0];
                num[h][1] += wp[h * QS_LDW + c] * a[h][1];
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) { n[h][0] += num[h][0]; n[h][1] += num[h][1]; }
    }
#pragma unroll
    for (int h = 0; h < G; ++h)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int64_t o = (r0 + h) * HD + d + i;
            out[o] = (n[h][i] / wp[h * QS_LDW + 65]) * (1.0f / (1.0f + expf(-gate[o])));
        }
}

// k_qsa_score for a prompt group, without LDS: a wave = 64 blocks, QT queries as SGPR operands. The key comes in 16 pieces of 8
// dims, a piece used by all the tile's queries. Each sum runs over the dims in the same order: the same bits. Isolated, 64
// queries: 96 -> 47 us over 2.5K blocks, 734 -> 355 us over 25K (a 100K chat), 1430 -> 763 us over 50K (QT 4; 8 and 16: slower).
template <int NH, int QT, int BW>
__global__ void __launch_bounds__(64 * BW) k_qs_score(const float * __restrict__ qi, const __half * __restrict__ ip, float * __restrict__ sc,
                                                      int64_t ldsc, int nq, QInt<&Q4Step::past> t0_, int P, float scale) {
    const int t0 = t0_.get();
    constexpr int DI = 128;
    const int qb = blockIdx.y * QT, j = blockIdx.x * 64 * BW + threadIdx.x;
    const int nqt = min(QT, nq - qb);
    if (j >= (t0 + qb + nqt) / P) return;   // not visible to the tile's last query
    const uint4 * kp = (const uint4 *) ip + (int64_t) (j >> 6) * 1024 + (j & 63);   // piece-major (q4_ipu): piece u at kp[(u + gs) % 16 * 64]
    const int gs = (j >> 6) & 15;   // the same for the whole wave
    const QS_CAS float * qp = (const QS_CAS float *) (qi + (int64_t) qb * NH * DI);
    float d0[QT][NH], d1[QT][NH];
#pragma unroll
    for (int q = 0; q < QT; ++q)
#pragma unroll
        for (int h = 0; h < NH; ++h) d0[q][h] = d1[q][h] = 0.0f;
    uint4 kw = kp[gs * 64];
    qs_f8 y[NH];   // the next (piece, query)'s values are asked for while this one is summed: the empty asm ties the order
#pragma unroll
    for (int h = 0; h < NH; ++h) y[h] = *(const QS_CAS qs_f8 *) (qp + h * DI);
#pragma unroll
    for (int u = 0; u < DI / 8; ++u) {
        uint4 kn;
        if (u + 1 < DI / 8) kn = kp[((u + 1 + gs) & 15) * 64];
        float2 f[4];
        const __half2 * h2 = (const __half2 *) &kw;
#pragma unroll
        for (int e = 0; e < 4; ++e) f[e] = __half22float2(h2[e]);
#pragma unroll
        for (int q = 0; q < QT; ++q) {
            const int un = q + 1 < QT ? u : u + 1, qn = q + 1 < QT ? min(q + 1, nqt - 1) : 0;
            qs_f8 yn[NH];
            if (un < DI / 8) {
                asm volatile("" : "+s"(qp));
#pragma unroll
                for (int h = 0; h < NH; ++h) yn[h] = *(const QS_CAS qs_f8 *) (qp + (qn * NH + h) * DI + 8 * un);
            }
#pragma unroll
            for (int h = 0; h < NH; ++h) {
#pragma unroll
                for (int e = 0; e < 4; ++e) { d0[q][h] += y[h][2 * e] * f[e].x; d1[q][h] += y[h][2 * e + 1] * f[e].y; }
                asm volatile("" : "+v"(d0[q][h]), "+v"(d1[q][h]), "+s"(qp), "+v"(kp));
            }
#pragma unroll
            for (int h = 0; h < NH; ++h) y[h] = yn[h];
        }
        kw = kn;
    }
#pragma unroll
    for (int q = 0; q < QT; ++q) {
        if (q >= nqt || j >= (t0 + qb + q + 1) / P) continue;
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < NH; ++h) s += fmaxf(d0[q][h] + d1[q][h], 0.0f);
        sc[(int64_t) (qb + q) * ldsc + j] = s * scale;
    }
}

// k_qsa_score_ip_q8 for a prompt group, without LDS: a wave = 64 blocks, QT queries as SGPR operands.
// Reads 8 coalesced uint4 pieces (16 int8 dims each) + 4 fp16 scales (32 dims/group) from piece-major ip_q8 (136 B/block).
// Accumulation order matches k_qsa_score_ip_q8 bit-for-bit.
template <int NH, int QT, int BW>
__global__ void __launch_bounds__(64 * BW) k_qs_score_ip_q8(const float * __restrict__ qi, const uint8_t * __restrict__ ip, float * __restrict__ sc,
                                                            int64_t ldsc, int nq, QInt<&Q4Step::past> t0_, int P, float scale) {
    const int t0 = t0_.get();
    constexpr int DI = 128;
    const int qb = blockIdx.y * QT, j = blockIdx.x * 64 * BW + threadIdx.x;
    const int nqt = min(QT, nq - qb);
    if (j >= (t0 + qb + nqt) / P) return;   // not visible to the tile's last query
    const int64_t g = (int64_t) (j >> 6);
    const int lane = j & 63, gs = (int) (g & 7);
    const uint8_t * grp = ip + g * (int64_t) (64 * Q4_IP_Q8_BYTES);
    const uint4 * kp = (const uint4 *) grp + lane;
    const __half * ks = (const __half *) (grp + 8192 + (lane << 3));
    const float kscale[4] = {__half2float(ks[0]), __half2float(ks[1]), __half2float(ks[2]), __half2float(ks[3])};
    const QS_CAS float * qp = (const QS_CAS float *) (qi + (int64_t) qb * NH * DI);
    float dot[QT][NH], d0[QT][NH], d1[QT][NH];
#pragma unroll
    for (int q = 0; q < QT; ++q)
#pragma unroll
        for (int h = 0; h < NH; ++h) dot[q][h] = d0[q][h] = d1[q][h] = 0.0f;
    uint4 kw = kp[gs * 64];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        uint4 kn;
        if (u + 1 < 8) kn = kp[((u + 1 + gs) & 7) * 64];
        const int8_t * kv = (const int8_t *) &kw;
        float kf[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) kf[e] = (float) kv[e];
#pragma unroll
        for (int q = 0; q < QT; ++q) {
            const int qr = min(q, nqt - 1);
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                const QS_CAS float * qh = qp + (qr * NH + h) * DI + 16 * u;
                const qs_f8 y0 = *(const QS_CAS qs_f8 *) qh;
                const qs_f8 y1 = *(const QS_CAS qs_f8 *) (qh + 8);
#pragma unroll
                for (int e = 0; e < 4; ++e) { d0[q][h] += y0[2 * e] * kf[2 * e]; d1[q][h] += y0[2 * e + 1] * kf[2 * e + 1]; }
#pragma unroll
                for (int e = 0; e < 4; ++e) { d0[q][h] += y1[2 * e] * kf[8 + 2 * e]; d1[q][h] += y1[2 * e + 1] * kf[8 + 2 * e + 1]; }
                if (u & 1) { dot[q][h] += (d0[q][h] + d1[q][h]) * kscale[u >> 1]; d0[q][h] = d1[q][h] = 0.0f; }
            }
        }
        kw = kn;
    }
#pragma unroll
    for (int q = 0; q < QT; ++q) {
        if (q >= nqt || j >= (t0 + qb + q + 1) / P) continue;
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < NH; ++h) s += fmaxf(dot[q][h], 0.0f);
        sc[(int64_t) (qb + q) * ldsc + j] = s * scale;
    }
}
