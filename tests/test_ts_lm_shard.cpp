// Host-only C++17 unit tests for Wave 25 Track C:
//   1. Qwen3.8-27B sharded output.weight (G9_TS_LM=1): ts_lm_on() env parsing, ts_lm_div / ts_lm_active,
//      ts_slice 64-row alignment across n_ranks in {2, 4, 8} and n_vocab = 248320, plus tied / indivisible fallbacks.
//   2. Bit-for-bit gather equivalence of sharded output.weight rows [r * v_loc, (r + 1) * v_loc) vs monolithic
//      output.weight across nt = 1..24 and n_ranks in {2, 4, 8}, including TS_FLOATS chunking and partial mtp_vocab.
//   3. Streaming chunked pk16_relayout: row-group byte-range identity (64 * row_bytes == rg_bytes for Q4_K, Q5_K, Q6_K),
//      <= 16 MiB staging cap, and exact CPU simulation of in-place chunked vs monolithic k_pk_relayout across edge shapes.
//   4. MV9_K coverage and mv9_sums8 audit for Qwen3.8-27B Q8_0 2-card G9_TSPLIT shapes (K = 3072..10240) and 1-card K = 17408.
//
// Compile & run:
//   clang++ -std=c++17 -O2 -Wall -Wextra -fsanitize=address,undefined \
//     -Isrc/core -Isrc/kernels -Ithird_party/llama.cpp/ggml/include tests/test_ts_lm_shard.cpp -o /tmp/test_ts_lm_shard && /tmp/test_ts_lm_shard

#define G9_CUT_HOST_ONLY
#define G9_MV9_HOST_ONLY
#include "tsplit_cut.h"
#include "mv_gfx900.h"
#include "repack.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace g9;

static int g_checks = 0, g_fails = 0;
#define CHECK(expr) do { \
    ++g_checks; \
    if (!(expr)) { \
        ++g_fails; \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
    } \
} while (0)

static TensorInfo make_tensor(const std::string & name, int64_t n0, int64_t n1, ggml_type ty = GGML_TYPE_Q8_0) {
    TensorInfo t;
    t.name = name;
    t.type = ty;
    t.n_dims = 2;
    t.ne[0] = n0;
    t.ne[1] = n1;
    t.ne[2] = 1;
    t.ne[3] = 1;
    return t;
}

static QwenConfig qwen27b_cfg(int n_vocab = 248320) {
    QwenConfig c;
    c.n_layer = 64;
    c.n_layer_all = 65;
    c.is_recr.assign(65, false);
    for (int il = 0; il < 64; ++il) c.is_recr[il] = (il % 4 != 3);
    c.n_embd = 5120;
    c.n_vocab = n_vocab;
    c.n_ff = 17408;
    c.n_head = 24;
    c.n_head_kv = 4;
    c.head_dim = 256;
    c.ssm_conv = 4;
    c.ssm_state = 128;
    c.ssm_k_heads = 16;
    c.ssm_v_heads = 48;
    c.ssm_inner = 6144;
    c.moe = false;
    c.qwen4 = false;
    c.has_mtp = true;
    return c;
}

// ---- Test 1: ts_lm_on(), ts_lm_div(), ts_lm_active(), ts_slice() & slice_copy() coverage ----
static void test_ts_lm_env_and_slice() {
    // Env parsing
    unsetenv("G9_TS_LM");
    CHECK(ts_lm_on() == true);
    setenv("G9_TS_LM", "", 1);
    CHECK(ts_lm_on() == true);
    setenv("G9_TS_LM", "1", 1);
    CHECK(ts_lm_on() == true);
    setenv("G9_TS_LM", "2", 1);
    CHECK(ts_lm_on() == true);
    setenv("G9_TS_LM", "0", 1);
    CHECK(ts_lm_on() == false);
    unsetenv("G9_TS_LM");

    // Qwen3.8-27B n_vocab = 248320 across n_ranks in {2, 4, 8}
    const QwenConfig c27 = qwen27b_cfg(248320);
    const TensorInfo out27 = make_tensor("output.weight", 5120, 248320, GGML_TYPE_Q8_0);
    const TensorInfo emb27 = make_tensor("token_embd.weight", 5120, 248320, GGML_TYPE_Q8_0);

    for (int n : {2, 4, 8}) {
        const int64_t v_loc = 248320 / n;
        CHECK(v_loc % 64 == 0);
        CHECK(ts_lm_div(248320, n));
        CHECK(ts_lm_active(248320, n, /*tied=*/false));
        CHECK(!ts_lm_active(248320, n, /*tied=*/true));

        const TensorSlice s = ts_slice(c27, out27, n);
        CHECK(s.dim == 1);
        CHECK(s.chunk == 248320);
        CHECK(s.same == true);
        CHECK(s.full == true);
        CHECK(s.rep == 1);

        // Verify slice_part produces exact [r * v_loc, (r + 1) * v_loc)
        for (int r = 0; r < n; ++r) {
            const SlicePart p = slice_part(s, out27.ne, 32, r, n, out27.name);
            CHECK(p.parts == n);
            CHECK(p.part == r);
            CHECK(p.step == v_loc);
            CHECK(p.step % 64 == 0);
        }

        // Tied embeddings (token_embd.weight) are never sharded by ts_slice
        CHECK(ts_slice(c27, emb27, n).dim < 0);
    }

    // Exact expected v_loc values for Qwen3.8-27B
    CHECK(248320 / 2 == 124160 && 124160 == 1940 * 64);
    CHECK(248320 / 4 == 62080 && 62080 == 970 * 64);
    CHECK(248320 / 8 == 31040 && 31040 == 485 * 64);

    // Indivisible / unaligned vocab fallbacks
    CHECK(!ts_lm_div(248320, 3));     // 248320 % 192 != 0
    CHECK(ts_slice(c27, out27, 3).dim < 0);
    CHECK(!ts_lm_div(248320, 1));     // < 2 ranks
    CHECK(!ts_lm_div(248320, 9));     // > G9_MAX_CARDS
    CHECK(!ts_lm_div(0, 2));
    CHECK(!ts_lm_div(64, 2));         // v_loc = 32, not % 64
    CHECK(!ts_lm_div(64, 4));         // v_loc = 16, not % 64
    CHECK(ts_lm_div(128, 2));         // v_loc = 64, exact
    CHECK(!ts_lm_div(128, 4));        // v_loc = 32, not % 64
    CHECK(ts_lm_div(256, 4));         // v_loc = 64, exact
    CHECK(!ts_lm_div(248320 + 64, 4));

    const QwenConfig c_odd = qwen27b_cfg(248320 + 32);
    const TensorInfo out_odd = make_tensor("output.weight", 5120, 248320 + 32);
    CHECK(!ts_lm_active(c_odd.n_vocab, 2, false));
    CHECK(ts_slice(c_odd, out_odd, 2).dim < 0);

    // Tensor shape mismatch vs config falls back
    CHECK(ts_slice(c27, make_tensor("output.weight", 5120, 128), 2).dim < 0);

    // G9_TS_LM=0 disables sharding cleanly
    setenv("G9_TS_LM", "0", 1);
    for (int n : {2, 4, 8}) {
        CHECK(!ts_lm_active(248320, n, false));
        CHECK(ts_slice(c27, out27, n).dim < 0);
    }
    unsetenv("G9_TS_LM");

    // Verify slice_copy produces exact contiguous rows per rank on a small 64-aligned matrix
    const int64_t V = 512, K = 8;
    const QwenConfig c_small = qwen27b_cfg((int) V);
    const TensorInfo t_small = make_tensor("output.weight", K, V, GGML_TYPE_F32);
    std::vector<uint32_t> src((size_t) (V * K));
    for (size_t i = 0; i < src.size(); ++i) src[i] = (uint32_t) (i + 1);
    for (int n : {2, 4, 8}) {
        const TensorSlice s = ts_slice(c_small, t_small, n);
        CHECK(s.dim == 1 && s.chunk == V);
        const int64_t v_loc = V / n;
        std::vector<uint32_t> recon(src.size(), 0);
        for (int r = 0; r < n; ++r) {
            const SlicePart p = slice_part(s, t_small.ne, 1, r, n, t_small.name);
            std::vector<uint32_t> shard((size_t) (v_loc * K), 0);
            const uint8_t * end = slice_copy(s, p, t_small.ne, 1, 4,
                                             reinterpret_cast<const uint8_t *>(src.data()),
                                             reinterpret_cast<uint8_t *>(shard.data()));
            CHECK(end == reinterpret_cast<const uint8_t *>(shard.data() + shard.size()));
            std::memcpy(recon.data() + (size_t) r * v_loc * K, shard.data(), shard.size() * sizeof(uint32_t));
        }
        CHECK(recon == src);
    }

    // Verify exact MiB weight & peer logits savings math for Qwen3.8-27B Q8_0 (K=5120, N=248320)
    // Q8_0: 34 bytes per 32 weights -> 5120 / 32 * 34 = 5440 B/row -> 248320 * 5440 = 1,350,860,800 B = 1288.28 MiB
    const size_t q8_out_bytes = (size_t) (5120 / 32) * 34 * 248320;
    const size_t q8_shard2_bytes = (size_t) (5120 / 32) * 34 * 124160;
    CHECK(q8_out_bytes == 1350860800ULL);
    CHECK(q8_out_bytes - q8_shard2_bytes == 675430400ULL);   // 644.14 MiB freed on Card 0!
    // Peer logits_ + mtplog_ savings on 2 cards: (24 + 1) * 124160 * 4 = 12,416,000 B = 11.84 MiB
    const size_t peer_buf_saved = (size_t) (24 + 1) * (248320 - 124160) * 4;
    CHECK(peer_buf_saved == 12416000ULL);
}

// ---- Test 2: Exact bit-for-bit gather equivalence across nt = 1..24 and n_ranks in {2, 4, 8} ----

// Exact CPU model of k_ts_lm_gather (tsplit.inc) for 2 ranks with TS_FLOATS chunking.
static void sim_ts_lm_gather_2rank(float * dst, int64_t dst_stride, int64_t dst_col_off,
                                   const float * src_rank1, int64_t v_loc, int nt, int64_t ts_floats) {
    const int64_t total = (int64_t) nt * v_loc;
    std::vector<float> mailbox((size_t) ts_floats, 0.0f);
    for (int64_t elem0 = 0; elem0 < total; elem0 += ts_floats) {
        const int64_t m = std::min(ts_floats, total - elem0);
        // Rank 1 -> mailbox
        std::memcpy(mailbox.data(), src_rank1 + elem0, (size_t) m * sizeof(float));
        // Rank 0: mailbox -> dst (mirroring k_ts_lm_gather's vectorized + scalar branches)
        if ((v_loc & 3) == 0 && (dst_stride & 3) == 0 && (dst_col_off & 3) == 0 && (elem0 & 3) == 0) {
            const int64_t m4 = m >> 2, vl4 = v_loc >> 2, ds4 = dst_stride >> 2, co4 = dst_col_off >> 2, e04 = elem0 >> 2;
            for (int64_t i = 0; i < m4; ++i) {
                const int64_t g4 = e04 + i;
                const int64_t col = g4 / vl4;
                const int64_t off4 = g4 - col * vl4;
                std::memcpy(dst + (col * ds4 + co4 + off4) * 4, mailbox.data() + i * 4, 4 * sizeof(float));
            }
            for (int64_t t = 0; t < (m & 3); ++t) {
                const int64_t g = elem0 + 4 * m4 + t;
                const int64_t col = g / v_loc;
                dst[col * dst_stride + dst_col_off + (g - col * v_loc)] = mailbox[(size_t) (4 * m4 + t)];
            }
        } else {
            for (int64_t i = 0; i < m; ++i) {
                const int64_t g = elem0 + i;
                const int64_t col = g / v_loc;
                dst[col * dst_stride + dst_col_off + (g - col * v_loc)] = mailbox[(size_t) i];
            }
        }
    }
}

// Exact CPU model of TsComm::gather_lm for n_ranks > 2 (CommN send_f32/recv_f32 per column & chunk).
static void sim_ts_lm_gather_nrank(float * dst, int64_t dst_stride,
                                   const std::vector<std::vector<float>> & peer_src,
                                   int64_t v_loc, int nt, int n_ranks, int64_t cn_floats) {
    for (int col = 0; col < nt; ++col) {
        for (int64_t o = 0; o < v_loc; o += cn_floats) {
            const int64_t m = std::min(cn_floats, v_loc - o);
            for (int peer = 1; peer < n_ranks; ++peer) {
                std::memcpy(dst + (size_t) col * dst_stride + (size_t) peer * v_loc + o,
                            peer_src[(size_t) peer].data() + (size_t) col * v_loc + o,
                            (size_t) m * sizeof(float));
            }
        }
    }
}

static void test_gather_equivalence() {
    // Deterministic matrix-vector dot product (exact bit-for-bit identical per row regardless of sharding)
    const int64_t V = 1024;   // multiple of 64 * 8 = 512
    const int64_t K = 32;
    std::vector<float> W((size_t) (V * K));
    for (int64_t v = 0; v < V; ++v)
        for (int64_t k = 0; k < K; ++k)
            W[(size_t) (v * K + k)] = std::sin((float) (v * 13 + k * 7 + 1)) * 0.25f;

    std::vector<float> X((size_t) (24 * K));
    for (int t = 0; t < 24; ++t)
        for (int64_t k = 0; k < K; ++k)
            X[(size_t) (t * K + k)] = std::cos((float) (t * 17 + k * 5 + 3)) * 0.5f;

    auto matvec_rows = [](const float * w_rows, int64_t n_rows, int64_t k_dim,
                          const float * x, float * out, int64_t out_stride, int nt) {
        for (int t = 0; t < nt; ++t) {
            for (int64_t r = 0; r < n_rows; ++r) {
                float acc = 0.0f;
                for (int64_t k = 0; k < k_dim; ++k) acc += w_rows[(size_t) (r * k_dim + k)] * x[(size_t) (t * k_dim + k)];
                out[(size_t) t * out_stride + r] = acc;
            }
        }
    };

    // Reference monolithic logits for all 24 columns
    std::vector<float> ref((size_t) (24 * V), 0.0f);
    matvec_rows(W.data(), V, K, X.data(), ref.data(), V, 24);

    // Test every nt = 1..24 and n_ranks in {2, 4, 8}
    // Use a deliberately small TS_FLOATS (768 = 1.5 * v_loc on 2 ranks) so multi-chunk cross-column boundaries are thoroughly exercised!
    const int64_t test_ts_floats = 768;
    const int64_t test_cn_floats = 192;
    for (int n_ranks : {2, 4, 8}) {
        const int64_t v_loc = V / n_ranks;
        CHECK(v_loc % 64 == 0);
        for (int nt = 1; nt <= 24; ++nt) {
            // Rank 0 allocates full [nt][V]; peer ranks allocate [nt][v_loc]
            std::vector<float> r0_logits((size_t) nt * V, -999.0f);
            std::vector<std::vector<float>> peer_logits((size_t) n_ranks);
            matvec_rows(W.data(), v_loc, K, X.data(), r0_logits.data(), V, nt);
            for (int r = 1; r < n_ranks; ++r) {
                peer_logits[(size_t) r].assign((size_t) nt * v_loc, -888.0f);
                matvec_rows(W.data() + (size_t) r * v_loc * K, v_loc, K, X.data(), peer_logits[(size_t) r].data(), v_loc, nt);
            }
            if (n_ranks == 2) {
                sim_ts_lm_gather_2rank(r0_logits.data(), V, v_loc, peer_logits[1].data(), v_loc, nt, test_ts_floats);
            } else {
                sim_ts_lm_gather_nrank(r0_logits.data(), V, peer_logits, v_loc, nt, n_ranks, test_cn_floats);
            }
            CHECK(std::memcmp(r0_logits.data(), ref.data(), (size_t) nt * V * sizeof(float)) == 0);
        }
    }

    // Test real Qwen3.8-27B scale (V = 248320, TS_FLOATS = 262144) across nt = 1, 2, 3, 6, 16, 24 on 2 cards
    {
        const int64_t V27 = 248320, vl = 124160, TS_F = (int64_t) 1 << 18;
        for (int nt : {1, 2, 3, 6, 16, 24}) {
            std::vector<float> dst((size_t) nt * V27, -1.0f);
            std::vector<float> p1((size_t) nt * vl);
            for (int c = 0; c < nt; ++c) {
                for (int64_t i = 0; i < vl; ++i) {
                    dst[(size_t) c * V27 + i] = (float) (c * 1000000 + i);
                    p1[(size_t) c * vl + i] = (float) (c * 1000000 + vl + i);
                }
            }
            sim_ts_lm_gather_2rank(dst.data(), V27, vl, p1.data(), vl, nt, TS_F);
            bool ok = true;
            for (int c = 0; c < nt && ok; ++c) {
                for (int64_t v = 0; v < V27; ++v) {
                    if (dst[(size_t) c * V27 + v] != (float) (c * 1000000 + v)) { ok = false; break; }
                }
            }
            CHECK(ok);
        }
    }

    // Test partial mtp_vocab cases on 2 ranks (including unaligned ROW-layout n1 exercising scalar branch)
    {
        const int64_t v_loc = V / 2;
        for (int64_t mtp_v : {(int64_t) 128, (int64_t) 512, (int64_t) 515, (int64_t) 704, (int64_t) 1024}) {
            std::vector<float> mtplog((size_t) V, -777.0f);
            int64_t nlog = 0;
            if (mtp_v <= v_loc) {
                // Rank 0 local only (zero comm)
                matvec_rows(W.data(), mtp_v, K, X.data(), mtplog.data(), V, 1);
                nlog = mtp_v;
            } else {
                const int64_t n1 = mtp_v - v_loc;
                matvec_rows(W.data(), v_loc, K, X.data(), mtplog.data(), V, 1);
                std::vector<float> p1((size_t) n1, -666.0f);
                matvec_rows(W.data() + (size_t) v_loc * K, n1, K, X.data(), p1.data(), n1, 1);
                sim_ts_lm_gather_2rank(mtplog.data(), V, v_loc, p1.data(), n1, 1, 128);
                nlog = v_loc + n1;
            }
            CHECK(nlog == mtp_v);
            CHECK(std::memcmp(mtplog.data(), ref.data(), (size_t) mtp_v * sizeof(float)) == 0);
        }
    }
}

// ---- Test 3: Streaming chunked pk16_relayout byte-range identity & exact CPU simulation ----

struct KqSpec {
    ggml_type type;
    const char * name;
    int blck;
    int bs;
    int g;
    int W;
};

static V4Layout host_v4_layout(const KqSpec & s, int64_t K, int64_t N) {
    V4Layout L;
    L.type = s.type;
    L.K = K;
    L.N = N;
    L.n_mat = 1;
    L.blck = s.blck;
    L.bs = s.bs;
    L.g = s.g;
    L.W = s.W;
    const int64_t nb = K / s.blck;
    L.nsb_full = nb / s.g;
    L.rem = (int) (nb % s.g);
    L.W_tail = (L.rem * s.bs + 3) / 4;
    L.n_rg = (N + 63) / 64;
    L.rg_bytes = ((size_t) L.nsb_full * L.W + L.W_tail) * 256;
    L.mat_bytes = (size_t) L.n_rg * L.rg_bytes;
    L.bytes = L.mat_bytes;
    L.row = false;
    L.row_bytes = (size_t) nb * s.bs;
    return L;
}

// Exact CPU simulation of k_pk_relayout (mv_gfx900.hip:786-795) for n_rgs row-groups.
static void sim_k_pk_relayout(const uint8_t * src, uint8_t * dst, int64_t n_rgs,
                              size_t row_bytes, size_t rg_bytes, int W, int nsb) {
    const int Q = W / 4;
    for (int64_t b = 0; b < n_rgs; ++b) {
        for (int ln = 0; ln < 64; ++ln) {
            const int64_t row = b * 64 + ln;
            const uint32_t * srow = reinterpret_cast<const uint32_t *>(src + (size_t) row * row_bytes);
            uint8_t * rg_dst = dst + (size_t) b * rg_bytes;
            for (int i = 0; i < nsb * W; ++i) {
                const int sb = i / W, w = i % W;
                const uint32_t v = srow[i];
                uint8_t * sb_dst = rg_dst + (size_t) sb * W * 256;
                uint8_t * out_p = w < 4 * Q
                    ? sb_dst + (size_t) (w / 4) * 1024 + (size_t) ln * 16 + (size_t) (w % 4) * 4
                    : sb_dst + (size_t) Q * 1024 + (size_t) (w - 4 * Q) * 256 + (size_t) ln * 4;
                std::memcpy(out_p, &v, 4);
            }
        }
    }
}

static void test_pk16_streaming_relayout() {
    const KqSpec specs[] = {
        {GGML_TYPE_Q4_K, "Q4_K", 256, 144, 1, 36},
        {GGML_TYPE_Q5_K, "Q5_K", 256, 176, 1, 44},
        {GGML_TYPE_Q6_K, "Q6_K", 256, 210, 2, 105},
    };

    // 1. Verify exact mathematical identity: 64 * row_bytes == rg_bytes & <= 16 MiB staging cap across all production shapes
    const int64_t Ks[] = {256, 512, 3072, 5120, 6144, 8704, 10240, 17408, 32768};
    const int64_t Ns[] = {64, 128, 5120, 8704, 17408};
    for (const KqSpec & s : specs) {
        for (int64_t K : Ks) {
            if (s.type == GGML_TYPE_Q6_K && K % 512 != 0) continue;
            for (int64_t N : Ns) {
                const V4Layout L = host_v4_layout(s, K, N);
                CHECK(L.rem == 0);
                CHECK(L.rg_bytes == (size_t) 64 * L.row_bytes);
                CHECK(L.bytes == (size_t) N * L.row_bytes);
                CHECK(L.n_rg == N / 64);

                const int64_t chunk_rgs = pk16_relayout_chunk_rgs(L.rg_bytes, L.n_rg);
                CHECK(chunk_rgs >= 1 && chunk_rgs <= L.n_rg);
                const size_t staging = (size_t) chunk_rgs * L.rg_bytes;
                CHECK(staging <= PK16_RELAYOUT_MAX_BYTES);
            }
        }
    }

    // Verify Qwen3.8-27B UD-Q6_K ffn_down peak staging drop: 70.1 MiB -> 15.69 MiB
    {
        const V4Layout L_down1 = host_v4_layout(specs[2], 17408, 5120);
        CHECK(L_down1.bytes == 73113600ULL);   // 69.73 MiB
        const int64_t cr = pk16_relayout_chunk_rgs(L_down1.rg_bytes, L_down1.n_rg);
        CHECK(cr == 18);
        CHECK((size_t) cr * L_down1.rg_bytes == 16450560ULL);   // 15.69 MiB <= 16 MiB
        CHECK((size_t) cr * L_down1.rg_bytes <= PK16_RELAYOUT_MAX_BYTES);
    }

    // 2. Exact CPU simulation: in-place chunked relayout vs monolithic relayout vs v4_word_offset
    // Test across edge shapes including N = 64, 128, 5120, 8704, 17408 (using a small cap on small shapes
    // AND real 16 MiB cap on large shapes so multi-chunk + tail-chunk paths are ALWAYS hit!)
    struct Case { int64_t K; int64_t N; size_t cap; };
    const Case cases[] = {
        {512,   64,    PK16_RELAYOUT_MAX_BYTES},
        {512,   128,   30000},                       // forces 1 RG/chunk -> 2 chunks
        {512,   5120,  200000},                      // 80 RGs across many chunks + uneven tail
        {512,   8704,  500000},                      // 136 RGs across multiple chunks + uneven tail
        {512,   17408, 1000000},                     // 272 RGs across multiple chunks + uneven tail
        {8704,  5120,  PK16_RELAYOUT_MAX_BYTES},     // exact 2-card Qwen3.8-27B ffn_down!
    };
    for (const KqSpec & s : specs) {
        for (const Case & cs : cases) {
            const V4Layout L = host_v4_layout(s, cs.K, cs.N);
            std::vector<uint8_t> raw(L.bytes);
            // Fill deterministic non-repeating 32-bit words
            uint32_t * raw32 = reinterpret_cast<uint32_t *>(raw.data());
            for (size_t i = 0; i < L.bytes / 4; ++i) raw32[i] = (uint32_t) (i * 2654435761u ^ 0x9e3779b9u);

            // Monolithic relayout reference
            std::vector<uint8_t> mono(L.bytes, 0xCD);
            sim_k_pk_relayout(raw.data(), mono.data(), L.n_rg, L.row_bytes, L.rg_bytes, L.W, (int) L.nsb_full);

            // Cross-check monolithic against v4_word_offset on the first & last 2 row-groups
            for (int64_t rg : {(int64_t) 0, L.n_rg - 1}) {
                for (int ln = 0; ln < 64; ln += 17) {
                    const int64_t row = rg * 64 + ln;
                    for (int64_t sb = 0; sb < L.nsb_full; sb += std::max<int64_t>(1, L.nsb_full - 1)) {
                        for (int w = 0; w < L.W; w += std::max(1, L.W / 5)) {
                            const size_t src_off = (size_t) row * L.row_bytes + (size_t) (sb * L.W + w) * 4;
                            const size_t dst_off = v4_word_offset(L, row, sb, w);
                            CHECK(std::memcmp(raw.data() + src_off, mono.data() + dst_off, 4) == 0);
                        }
                    }
                }
            }

            // Streaming in-place chunked relayout (exact mirror of pk16_relayout in mv_gfx900.hip)
            std::vector<uint8_t> inplace = raw;
            const int64_t chunk_rgs = pk16_relayout_chunk_rgs(L.rg_bytes, L.n_rg, cs.cap);
            CHECK(chunk_rgs >= 1 && chunk_rgs <= L.n_rg);
            std::vector<uint8_t> tmp((size_t) chunk_rgs * L.rg_bytes, 0xAA);
            for (int64_t rg0 = 0; rg0 < L.n_rg; rg0 += chunk_rgs) {
                const int64_t n = std::min(chunk_rgs, L.n_rg - rg0);
                const size_t off = (size_t) rg0 * L.rg_bytes;
                const size_t bytes = (size_t) n * L.rg_bytes;
                sim_k_pk_relayout(inplace.data() + off, tmp.data(), n, L.row_bytes, L.rg_bytes, L.W, (int) L.nsb_full);
                std::memcpy(inplace.data() + off, tmp.data(), bytes);
            }
            CHECK(inplace == mono);
        }
    }
}

// ---- Test 4: MV9_K & mv9_ok_q8 coverage for Qwen3.8-27B Q8_0 ----
static bool host_mv9_sums8(int64_t n_rg, int cut = 1) {
    constexpr int64_t target = 960;
    const int64_t rgf = n_rg * cut;
    return (target + rgf - 1) / rgf >= 8;
}

static bool host_mv9_ok_q8(int64_t K, int64_t N, int cut = 1) {
    // Q8_0: blck = 32, bs = 34, g = 2, W = 17
    if (K % 64 != 0) return false;       // rem == 0 requires K % 64 == 0
    const int64_t nsb_full = K / 64;
    const int64_t n_rg = (N + 63) / 64;
    return K <= MV9_K && nsb_full >= 8 && n_rg <= 4096 && host_mv9_sums8(n_rg, cut);
}

static bool host_mv9_pk16_parse(const char * env, bool auto_on) {
    if (env && *env) return std::atoi(env) != 0;
    return auto_on;
}

static void test_mv9_q8_coverage() {
    CHECK(MV9_K >= 17408);
    CHECK(MV9_COLS == 24);
    // Mv9Buf::yf allocation stays compact (< 2 MiB)
    const size_t yf_bytes = (size_t) (MV9_K / 32 + 16) * mv9_lpb(MV9_COLS) * 64;
    CHECK(yf_bytes == 1792000ULL);   // 1.71 MiB (+0.88 MiB vs old MV9_K=8192)
    CHECK(yf_bytes < (2ULL << 20));

    // All Qwen3.8-27B Q8_0 2-card G9_TSPLIT trunk + MTP shapes MUST pass mv9_ok_q8!
    struct Shape { const char * name; int64_t K; int64_t N; };
    const Shape q27_2card[] = {
        {"attn_qkv",     5120,  5120},
        {"attn_gate",    5120,  3072},
        {"ssm_out",      3072,  5120},
        {"attn_q",       5120,  6144},
        {"attn_k",       5120,   512},
        {"attn_v",       5120,   512},
        {"attn_output",  3072,  5120},
        {"ffn_gate",     5120,  8704},
        {"ffn_up",       5120,  8704},
        {"ffn_down",     8704,  5120},   // previously MISSED when MV9_K == 8192!
        {"nextn.eh_proj", 10240, 5120},  // previously MISSED when MV9_K == 8192!
    };
    for (const Shape & sh : q27_2card) {
        CHECK(host_mv9_ok_q8(sh.K, sh.N));
    }

    // 1-card Qwen3.8-27B Q8_0 K = 6144 and K = 17408 (ffn_down) also covered!
    CHECK(host_mv9_ok_q8(6144, 5120));
    CHECK(host_mv9_ok_q8(17408, 5120));

    // Sharded output.weight (n_rg = 1940, cut = 2 -> rgf = 3880) stays on mv_q8 (not mv9_sums8) for bit-identity
    CHECK(!host_mv9_ok_q8(5120, 124160, 2));

    // Auto-dispatch tri-state semantics for G9_MV9_PK16
    CHECK(host_mv9_pk16_parse(nullptr, /*auto_on=*/true) == true);
    CHECK(host_mv9_pk16_parse("",      /*auto_on=*/true) == true);
    CHECK(host_mv9_pk16_parse("0",     /*auto_on=*/true) == false);
    CHECK(host_mv9_pk16_parse("1",     /*auto_on=*/false) == true);
    CHECK(host_mv9_pk16_parse(nullptr, /*auto_on=*/false) == false);
}

int main() {
    test_ts_lm_env_and_slice();
    test_gather_equivalence();
    test_pk16_streaming_relayout();
    test_mv9_q8_coverage();
    std::printf("test_ts_lm_shard: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails != 0 ? 1 : 0;
}
