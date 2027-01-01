// Standalone C++17 host unit tests for Wave 24 Track A:
// Hybrid-SSM (GDN) + QSA Token-Tree Speculative Verification on Qwen4-35B-A3B.
//
// Build & run on macOS or Linux (zero GPU / HIP dependency):
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror tests/test_qwen4_tree.cpp -o /tmp/test_qwen4_tree && /tmp/test_qwen4_tree
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined tests/test_qwen4_tree.cpp -o /tmp/test_qwen4_tree_asan && /tmp/test_qwen4_tree_asan
#define G9_Q4_TREE_HEADER_ONLY
#include "../src/models/qwen3.8-27b/qwen35.h"
#include "../src/models/qwen4-35b-a3b/qwen4_tree_runner.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace g9;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); } \
} while (0)

static bool bit_eq(float a, float b) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

static bool vec_bit_eq(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!bit_eq(a[i], b[i])) return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// 1. Q4TreeSpec invariants, DFS-preorder validation, fork-slot LIFO assignment
// -----------------------------------------------------------------------------
static void test_tree_spec_invariants() {
    // Linear chains 1..16
    for (int n = 1; n <= Q4TreeSpec::MAX_NODES; ++n) {
        int32_t toks[16];
        for (int i = 0; i < n; ++i) toks[i] = 100 + i;
        Q4TreeSpec t = Q4TreeSpec::linear(toks, n);
        CHECK(t.valid(), "linear tree valid");
        CHECK(t.is_linear(), "linear tree is_linear");
        CHECK(t.n == n, "linear tree node count");
        CHECK(t.n_forks == 0, "linear tree uses 0 fork slots");
        CHECK(t.max_depth() == n - 1, "linear tree max_depth");
        for (int i = 0; i < n; ++i) {
            CHECK(t.depth[i] == i, "linear depth");
            CHECK(t.anc_mask[i] == (uint16_t) ((1u << (i + 1)) - 1u), "linear anc_mask");
            CHECK(t.fork_slot[i] == -1 && t.reload_slot[i] == -1, "linear has no fork/reload");
        }
    }

    // Valid DFS-preorder 2-branch hybrid tree (shared prefix 0->1, fork at 1 -> {2->3, 4->5}):
    //   0 -> 1 -> 2 -> 3
    //          \-> 4 -> 5
    Q4TreeSpec t;
    t.init_root(10);
    CHECK(t.add_node(20, 0) == 1, "add node 1");
    CHECK(t.add_node(30, 1) == 2, "add node 2");
    CHECK(t.add_node(40, 2) == 3, "add node 3");
    CHECK(t.add_node(50, 1) == 4, "add node 4");
    CHECK(t.add_node(60, 4) == 5, "add node 5");
    CHECK(t.finalize() && t.valid(), "2-branch DFS tree valid");
    CHECK(!t.is_linear(), "2-branch not linear");
    CHECK(t.n_forks == 1, "2-branch uses 1 fork slot");
    CHECK(t.fork_slot[0] == -1 && t.fork_slot[1] == 0 && t.fork_slot[2] == -1 && t.fork_slot[4] == -1, "fork_slot at node 1");
    CHECK(t.reload_slot[1] == -1 && t.reload_slot[2] == -1 && t.reload_slot[3] == -1 && t.reload_slot[4] == 0 && t.reload_slot[5] == -1, "reload_slot at node 4");
    CHECK(t.anc_mask[0] == 0b000001u, "anc_mask[0]");
    CHECK(t.anc_mask[1] == 0b000011u, "anc_mask[1]");
    CHECK(t.anc_mask[2] == 0b000111u, "anc_mask[2]");
    CHECK(t.anc_mask[3] == 0b001111u, "anc_mask[3]");
    CHECK(t.anc_mask[4] == 0b010011u, "anc_mask[4] sees 0,1,4 not 2,3");
    CHECK(t.anc_mask[5] == 0b110011u, "anc_mask[5] sees 0,1,4,5 not 2,3");

    // 3-way fork at root: 0 -> {1, 2, 3}
    Q4TreeSpec t3;
    t3.init_root(1);
    t3.add_node(2, 0);
    t3.add_node(3, 0);
    t3.add_node(4, 0);
    CHECK(t3.finalize() && t3.valid(), "3-way root fork valid");
    CHECK(t3.n_forks == 1, "3-way root fork reuses single slot 0");
    CHECK(t3.fork_slot[0] == 0 && t3.reload_slot[1] == -1 && t3.reload_slot[2] == 0 && t3.reload_slot[3] == 0, "3-way reload slots");

    // Reject non-DFS (BFS) ordering: 0 -> {1, 2}, then 3 under 1 (backtracking to non-ancestor of 2!)
    Q4TreeSpec bfs;
    bfs.init_root(1);
    bfs.add_node(2, 0);
    bfs.add_node(3, 0);
    bfs.add_node(4, 1);
    CHECK(!bfs.finalize() && !bfs.valid(), "BFS non-DFS ordering rejected");

    // Reject duplicate sibling under same parent
    CHECK(t.add_node(50, 1) == -1, "duplicate sibling rejected by add_node");

    // Reject invalid paths
    int p_ok[4] = {0, 1, 4, 5};
    int p_bad1[3] = {1, 4, 5};
    int p_bad2[3] = {0, 1, 5};
    CHECK(t.valid_path(p_ok, 4), "valid_path accepts root-to-leaf");
    CHECK(!t.valid_path(p_bad1, 3), "valid_path rejects non-zero root");
    CHECK(!t.valid_path(p_bad2, 3), "valid_path rejects skipped parent");

    // Worst-case complete 15-node binary tree via TokenTree -> from_token_tree (smallest-subtree-first DFS)
    TokenTree bin;
    bin.add_root(1000);
    for (int i = 0; i < 7; ++i) {
        bin.add_child(i, 2000 + 2 * i, 0.6f);
        bin.add_child(i, 2000 + 2 * i + 1, 0.4f);
    }
    CHECK(bin.n == 15 && bin.valid(), "15-node complete binary TokenTree valid");
    Q4TreeSpec qbin;
    int o2s[16], s2o[16];
    CHECK(Q4TreeSpec::from_token_tree(bin, qbin, o2s, s2o), "from_token_tree 15-node complete binary");
    CHECK(qbin.valid() && qbin.n == 15, "converted 15-node binary tree valid");
    CHECK(qbin.n_forks <= 3 && qbin.n_forks <= Q4TreeSpec::MAX_FORKS, "15-node complete binary uses <= 3 fork slots");
    for (int i = 0; i < 15; ++i) {
        CHECK(s2o[o2s[i]] == i, "bijection s2o[o2s[i]] == i");
        CHECK(qbin.tokens[i] == bin.tok[o2s[i]], "token preserved across DFS reorder");
        CHECK(qbin.depth[i] == bin.depth[o2s[i]], "depth preserved across DFS reorder");
    }

    // 200 random TokenTrees of sizes 1..16 -> smallest-subtree-first DFS MUST always succeed with n_forks <= 3!
    std::mt19937 rng(2401);
    for (int trial = 0; trial < 200; ++trial) {
        const int target_n = 1 + (int) (rng() % 16);
        TokenTree tt;
        tt.add_root(1 + (int32_t) (rng() % 500));
        int next_tok = 1000;
        while (tt.n < target_n) {
            const int p = (int) (rng() % (unsigned) tt.n);
            const float cp = 0.1f + 0.8f * ((float) (rng() % 100) / 100.0f);
            tt.add_child(p, next_tok++, cp);
        }
        Q4TreeSpec qt;
        const bool ok = Q4TreeSpec::from_token_tree(tt, qt, o2s, s2o);
        CHECK(ok && qt.valid() && qt.n == target_n, "random tree DFS conversion valid");
        CHECK(qt.n_forks <= 3, "smallest-subtree-first DFS guarantees n_forks <= 3 for all N <= 16");
        TokenTree rt = qt.to_token_tree();
        CHECK(rt.valid() && rt.n == qt.n, "to_token_tree roundtrip valid");
    }
}

// -----------------------------------------------------------------------------
// 2. Exact CPU Reference Simulation of k_gdn_tree + k_gdn_commit_tree vs decode()
// -----------------------------------------------------------------------------
struct GdnRefConfig {
    int Hk = 2;
    int H = 4;
    int SV = 16;   // scaled state dim (exact same recurrence math as SV=128)
    int KC = 4;
    float eps = 1e-6f;
    int key_dim() const { return Hk * SV; }
    int conv_dim() const { return 2 * Hk * SV + H * SV; }
};

struct GdnRefWeights {
    std::vector<float> cw;   // [conv_dim][KC]
    std::vector<float> dt;   // [H]
    std::vector<float> sa;   // [H]
    std::vector<float> nw;   // [SV]
};

struct GdnRefState {
    std::vector<float> S;     // [H][SV][SV]
    std::vector<float> conv;  // [conv_dim][KC - 1]
};

struct GdnTokenInput {
    std::vector<float> qkv;   // [conv_dim]
    std::vector<float> z;     // [H * SV]
    std::vector<float> alpha; // [H]
    std::vector<float> beta;  // [H]
};

static inline float silu_f(float x) { return x / (1.0f + std::exp(-x)); }

// Exact single-token sequential GDN decode step (mutates state in place, returns y [H * SV]).
static std::vector<float> gdn_decode_step(const GdnRefConfig & cfg, const GdnRefWeights & w,
                                          GdnRefState & state, const GdnTokenInput & in) {
    const int Hk = cfg.Hk, H = cfg.H, SV = cfg.SV, KC = cfg.KC, KD = cfg.key_dim(), CD = cfg.conv_dim();
    const float scale = 1.0f / std::sqrt((float) SV);
    std::vector<float> y((size_t) H * SV, 0.0f);

    // Compute per-channel conv + silu and update conv window
    std::vector<float> co((size_t) CD, 0.0f);
    for (int ch = 0; ch < CD; ++ch) {
        float win[8];
        for (int i = 0; i < KC - 1; ++i) win[i] = state.conv[(size_t) ch * (KC - 1) + i];
        win[KC - 1] = in.qkv[(size_t) ch];
        float s = 0.0f;
        for (int i = 0; i < KC; ++i) s += win[i] * w.cw[(size_t) ch * KC + i];
        co[(size_t) ch] = silu_f(s);
        for (int i = 0; i < KC - 1; ++i) state.conv[(size_t) ch * (KC - 1) + i] = win[i + 1];
    }

    for (int h = 0; h < H; ++h) {
        const int hk = h % Hk;
        // 1. gates
        const float x = in.alpha[h] + w.dt[h];
        const float sp = x > 20.0f ? x : std::log1p(std::exp(x));
        const float g = sp * w.sa[h];
        const float be = 1.0f / (1.0f + std::exp(-in.beta[h]));

        // 3. l2norm q, k
        std::vector<float> q(SV), k(SV), v(SV);
        float sq = 0.0f, sk = 0.0f;
        for (int i = 0; i < SV; ++i) {
            q[i] = co[(size_t) hk * SV + i];
            k[i] = co[(size_t) KD + (size_t) hk * SV + i];
            v[i] = co[(size_t) 2 * KD + (size_t) h * SV + i];
            sq += q[i] * q[i];
            sk += k[i] * k[i];
        }
        const float scq = (1.0f / std::sqrt(sq / SV + cfg.eps / SV)) * scale;
        const float sck = (1.0f / std::sqrt(sk / SV + cfg.eps / SV)) * scale;
        for (int i = 0; i < SV; ++i) { q[i] *= scq; k[i] *= sck; }

        // 4. delta recurrence on S[h][col][row]
        const float eg = std::exp(g);
        std::vector<float> so(SV, 0.0f);
        float * Sh = state.S.data() + (size_t) h * SV * SV;
        for (int col = 0; col < SV; ++col) {
            float * row = Sh + (size_t) col * SV;
            float kv = 0.0f;
            for (int r = 0; r < SV; ++r) kv += row[r] * k[r];
            const float delta = (v[col] - eg * kv) * be;
            float at = 0.0f;
            for (int r = 0; r < SV; ++r) {
                row[r] = eg * row[r] + k[r] * delta;
                at += row[r] * q[r];
            }
            so[col] = at * scale;
        }

        // 5. gated rms norm
        float ss = 0.0f;
        for (int i = 0; i < SV; ++i) ss += so[i] * so[i];
        const float sc = 1.0f / std::sqrt(ss / SV + cfg.eps);
        for (int i = 0; i < SV; ++i) {
            const float zz = in.z[(size_t) h * SV + i];
            y[(size_t) h * SV + i] = (sc * so[i] * w.nw[i]) * silu_f(zz);
        }
    }
    return y;
}

struct GdnTreeSaved {
    std::vector<std::vector<float>> y;    // [nt][H * SV]
    std::vector<std::vector<float>> qkv;  // [nt][CD]
    std::vector<std::vector<float>> ks;   // [nt][Hk * SV]
    std::vector<std::vector<float>> vs;   // [nt][H * SV]
    std::vector<std::vector<float>> gs;   // [nt][H * 2]
};

// Exact CPU mirror of k_gdn_tree: DFS preorder with fork_s / fork_c stack, never mutates permanent state.
static GdnTreeSaved gdn_tree_forward(const GdnRefConfig & cfg, const GdnRefWeights & w,
                                     const GdnRefState & perm_state, const Q4TreeSpec & tree,
                                     const std::vector<GdnTokenInput> & inputs) {
    const int Hk = cfg.Hk, H = cfg.H, SV = cfg.SV, KC = cfg.KC, KD = cfg.key_dim(), CD = cfg.conv_dim();
    const float scale = 1.0f / std::sqrt((float) SV);
    const int nt = tree.n;

    GdnTreeSaved out;
    out.y.assign((size_t) nt, std::vector<float>((size_t) H * SV, 0.0f));
    out.qkv.assign((size_t) nt, std::vector<float>((size_t) CD, 0.0f));
    out.ks.assign((size_t) nt, std::vector<float>((size_t) Hk * SV, 0.0f));
    out.vs.assign((size_t) nt, std::vector<float>((size_t) H * SV, 0.0f));
    out.gs.assign((size_t) nt, std::vector<float>((size_t) H * 2, 0.0f));

    // Per-block private fork stack matching k_gdn_tree layout: [fork_slot][h]
    std::vector<float> fork_s((size_t) std::max(1, tree.n_forks) * H * SV * SV, 0.0f);
    std::vector<float> fork_c((size_t) std::max(1, tree.n_forks) * H * 3 * SV * (KC - 1), 0.0f);

    for (int h = 0; h < H; ++h) {
        const int hk = h % Hk;
        // Register copies of S[h] and private 3*SV conv windows for block h
        std::vector<float> m(perm_state.S.begin() + (ptrdiff_t) h * SV * SV,
                             perm_state.S.begin() + (ptrdiff_t) (h + 1) * SV * SV);
        std::vector<float> st((size_t) 3 * SV * (KC - 1), 0.0f);
        auto ch_of = [&](int part, int j) {
            return part == 0 ? hk * SV + j : part == 1 ? KD + hk * SV + j : 2 * KD + h * SV + j;
        };
        for (int p = 0; p < 3; ++p)
            for (int j = 0; j < SV; ++j)
                for (int i = 0; i < KC - 1; ++i)
                    st[(size_t) (p * SV + j) * (KC - 1) + i] = perm_state.conv[(size_t) ch_of(p, j) * (KC - 1) + i];

        for (int tk = 0; tk < nt; ++tk) {
            const int rslot = (int) tree.reload_slot[tk];
            if (rslot >= 0) {
                const float * fs = fork_s.data() + ((size_t) rslot * H + h) * SV * SV;
                std::memcpy(m.data(), fs, (size_t) SV * SV * sizeof(float));
                const float * fc = fork_c.data() + ((size_t) rslot * H + h) * 3 * SV * (KC - 1);
                std::memcpy(st.data(), fc, (size_t) 3 * SV * (KC - 1) * sizeof(float));
            }
            const GdnTokenInput & in = inputs[(size_t) tk];
            if (h == 0) out.qkv[(size_t) tk] = in.qkv;

            const float x = in.alpha[h] + w.dt[h];
            const float sp = x > 20.0f ? x : std::log1p(std::exp(x));
            const float g = sp * w.sa[h];
            const float be = 1.0f / (1.0f + std::exp(-in.beta[h]));

            std::vector<float> q(SV), k(SV), v(SV);
            for (int p = 0; p < 3; ++p) {
                for (int j = 0; j < SV; ++j) {
                    const int ch = ch_of(p, j);
                    float win[8];
                    for (int i = 0; i < KC - 1; ++i) win[i] = st[(size_t) (p * SV + j) * (KC - 1) + i];
                    win[KC - 1] = in.qkv[(size_t) ch];
                    float s = 0.0f;
                    for (int i = 0; i < KC; ++i) s += win[i] * w.cw[(size_t) ch * KC + i];
                    const float o = silu_f(s);
                    if (p == 0) q[j] = o; else if (p == 1) k[j] = o; else v[j] = o;
                    for (int i = 0; i < KC - 1; ++i) st[(size_t) (p * SV + j) * (KC - 1) + i] = win[i + 1];
                }
            }

            float sq = 0.0f, sk = 0.0f;
            for (int i = 0; i < SV; ++i) { sq += q[i] * q[i]; sk += k[i] * k[i]; }
            const float scq = (1.0f / std::sqrt(sq / SV + cfg.eps / SV)) * scale;
            const float sck = (1.0f / std::sqrt(sk / SV + cfg.eps / SV)) * scale;
            for (int i = 0; i < SV; ++i) { q[i] *= scq; k[i] *= sck; }

            if (h < Hk) {
                for (int i = 0; i < SV; ++i) out.ks[(size_t) tk][(size_t) hk * SV + i] = k[i];
            }
            for (int i = 0; i < SV; ++i) out.vs[(size_t) tk][(size_t) h * SV + i] = v[i];
            out.gs[(size_t) tk][(size_t) h * 2] = g;
            out.gs[(size_t) tk][(size_t) h * 2 + 1] = be;

            const float eg = std::exp(g);
            std::vector<float> so(SV, 0.0f);
            for (int col = 0; col < SV; ++col) {
                float * row = m.data() + (size_t) col * SV;
                float kv = 0.0f;
                for (int r = 0; r < SV; ++r) kv += row[r] * k[r];
                const float delta = (v[col] - eg * kv) * be;
                float at = 0.0f;
                for (int r = 0; r < SV; ++r) {
                    row[r] = eg * row[r] + k[r] * delta;
                    at += row[r] * q[r];
                }
                so[col] = at * scale;
            }

            float ss = 0.0f;
            for (int i = 0; i < SV; ++i) ss += so[i] * so[i];
            const float sc = 1.0f / std::sqrt(ss / SV + cfg.eps);
            for (int i = 0; i < SV; ++i) {
                const float zz = in.z[(size_t) h * SV + i];
                out.y[(size_t) tk][(size_t) h * SV + i] = (sc * so[i] * w.nw[i]) * silu_f(zz);
            }

            const int fslot = (int) tree.fork_slot[tk];
            if (fslot >= 0) {
                float * fs = fork_s.data() + ((size_t) fslot * H + h) * SV * SV;
                std::memcpy(fs, m.data(), (size_t) SV * SV * sizeof(float));
                float * fc = fork_c.data() + ((size_t) fslot * H + h) * 3 * SV * (KC - 1);
                std::memcpy(fc, st.data(), (size_t) 3 * SV * (KC - 1) * sizeof(float));
            }
        }
    }
    return out;
}

// Exact CPU mirror of k_gdn_commit_tree: replays saved (qkv, ks, vs, gs) along accepted_nodes[0..n_acc-1].
static void gdn_tree_commit(const GdnRefConfig & cfg, GdnRefState & perm_state,
                            const GdnTreeSaved & saved, const int * accepted_nodes, int n_acc) {
    const int Hk = cfg.Hk, H = cfg.H, SV = cfg.SV, KC = cfg.KC, CD = cfg.conv_dim();
    for (int h = 0; h < H; ++h) {
        const int hk = h % Hk;
        float * Sh = perm_state.S.data() + (size_t) h * SV * SV;
        for (int col = 0; col < SV; ++col) {
            float * row = Sh + (size_t) col * SV;
            for (int step = 0; step < n_acc; ++step) {
                const int tk = accepted_nodes[step];
                const float * k = saved.ks[(size_t) tk].data() + (size_t) hk * SV;
                const float eg = std::exp(saved.gs[(size_t) tk][(size_t) h * 2]);
                const float be = saved.gs[(size_t) tk][(size_t) h * 2 + 1];
                float kv = 0.0f;
                for (int r = 0; r < SV; ++r) kv += row[r] * k[r];
                const float delta = (saved.vs[(size_t) tk][(size_t) h * SV + col] - eg * kv) * be;
                for (int r = 0; r < SV; ++r) row[r] = eg * row[r] + k[r] * delta;
            }
        }
    }
    for (int ch = 0; ch < CD; ++ch) {
        float st[8];
        for (int i = 0; i < KC - 1; ++i) st[i] = perm_state.conv[(size_t) ch * (KC - 1) + i];
        for (int step = 0; step < n_acc; ++step) {
            const int tk = accepted_nodes[step];
            for (int i = 0; i + 1 < KC - 1; ++i) st[i] = st[i + 1];
            st[KC - 2] = saved.qkv[(size_t) tk][(size_t) ch];
        }
        for (int i = 0; i < KC - 1; ++i) perm_state.conv[(size_t) ch * (KC - 1) + i] = st[i];
    }
}

static void test_gdn_tree_bit_exact() {
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    GdnRefConfig cfg;
    GdnRefWeights w;
    w.cw.resize((size_t) cfg.conv_dim() * cfg.KC);
    w.dt.resize((size_t) cfg.H);
    w.sa.resize((size_t) cfg.H);
    w.nw.resize((size_t) cfg.SV);
    for (float & v : w.cw) v = dist(rng);
    for (float & v : w.dt) v = dist(rng);
    for (float & v : w.sa) v = -0.1f - std::fabs(dist(rng));
    for (float & v : w.nw) v = 0.8f + 0.4f * dist(rng);

    auto rand_input = [&]() {
        GdnTokenInput in;
        in.qkv.resize((size_t) cfg.conv_dim());
        in.z.resize((size_t) cfg.H * cfg.SV);
        in.alpha.resize((size_t) cfg.H);
        in.beta.resize((size_t) cfg.H);
        for (float & v : in.qkv) v = dist(rng);
        for (float & v : in.z) v = dist(rng);
        for (float & v : in.alpha) v = dist(rng);
        for (float & v : in.beta) v = dist(rng);
        return in;
    };

    // Build a diverse suite of trees: linear, 2-branch hybrid, 3-branch DFlash, deep 16-node, and 40 random trees
    std::vector<Q4TreeSpec> suite;
    {
        int32_t lin[8] = {10, 11, 12, 13, 14, 15, 16, 17};
        suite.push_back(Q4TreeSpec::linear(lin, 8));
        int32_t a[6] = {20, 21, 22, 23, 24, 25};
        int32_t b[6] = {20, 21, 99, 98, 97, 96};
        suite.push_back(Q4TreeSpec::build_hybrid(10, a, 6, b, 6, 16));
        int32_t ids[7 * 3];
        float probs[7 * 3];
        for (int r = 0; r < 7; ++r) {
            ids[r * 3 + 0] = 300 + r * 10 + 0; probs[r * 3 + 0] = 0.55f;
            ids[r * 3 + 1] = 300 + r * 10 + 1; probs[r * 3 + 1] = 0.30f;
            ids[r * 3 + 2] = 300 + r * 10 + 2; probs[r * 3 + 2] = 0.15f;
        }
        suite.push_back(Q4TreeSpec::from_dflash_topk(50, ids, probs, 7, 3, 16));
    }
    for (int t = 0; t < 40; ++t) {
        const int target_n = 2 + (int) (rng() % 15);
        TokenTree tt;
        tt.add_root(1);
        int tok = 2;
        while (tt.n < target_n) tt.add_child((int) (rng() % (unsigned) tt.n), tok++, 0.5f);
        Q4TreeSpec qt;
        CHECK(Q4TreeSpec::from_token_tree(tt, qt), "suite random tree valid");
        suite.push_back(qt);
    }

    // Initial non-zero state (as if after prompt prefill)
    GdnRefState base_state;
    base_state.S.resize((size_t) cfg.H * cfg.SV * cfg.SV);
    base_state.conv.resize((size_t) cfg.conv_dim() * (cfg.KC - 1));
    for (float & v : base_state.S) v = dist(rng);
    for (float & v : base_state.conv) v = dist(rng);

    int total_nodes_checked = 0;
    int total_paths_committed = 0;
    for (const Q4TreeSpec & tree : suite) {
        std::vector<GdnTokenInput> inputs((size_t) tree.n);
        for (int i = 0; i < tree.n; ++i) inputs[(size_t) i] = rand_input();

        const GdnRefState snap = base_state;
        const GdnTreeSaved saved = gdn_tree_forward(cfg, w, base_state, tree, inputs);
        // Permanent state must not be touched by forward
        CHECK(vec_bit_eq(base_state.S, snap.S) && vec_bit_eq(base_state.conv, snap.conv), "k_gdn_tree does not mutate permanent S/conv");

        // Verify EVERY node output AND EVERY root-to-node commit path against sequential decode()!
        for (int u = 0; u < tree.n; ++u) {
            int path[16];
            const int plen = tree.ancestor_path(u, path);
            GdnRefState seq_state = base_state;
            std::vector<float> seq_y;
            for (int k = 0; k < plen; ++k) {
                seq_y = gdn_decode_step(cfg, w, seq_state, inputs[(size_t) path[k]]);
            }
            CHECK(vec_bit_eq(saved.y[(size_t) u], seq_y), "k_gdn_tree node output bit-identical to sequential decode()");
            ++total_nodes_checked;

            GdnRefState commit_state = base_state;
            gdn_tree_commit(cfg, commit_state, saved, path, plen);
            CHECK(vec_bit_eq(commit_state.S, seq_state.S), "k_gdn_commit_tree S bit-identical to sequential decode()");
            CHECK(vec_bit_eq(commit_state.conv, seq_state.conv), "k_gdn_commit_tree conv bit-identical to sequential decode()");
            ++total_paths_committed;
        }
    }
    CHECK(total_nodes_checked > 300 && total_paths_committed > 300, "checked > 300 GDN tree nodes and commit paths");

    // Multi-round chain: 5 consecutive tree verify + commit rounds vs full sequential decode()
    GdnRefState chain_tree = base_state;
    GdnRefState chain_seq = base_state;
    for (int round = 0; round < 5; ++round) {
        const Q4TreeSpec & tree = suite[(size_t) (1 + round)];
        std::vector<GdnTokenInput> inputs((size_t) tree.n);
        for (int i = 0; i < tree.n; ++i) inputs[(size_t) i] = rand_input();
        const GdnTreeSaved saved = gdn_tree_forward(cfg, w, chain_tree, tree, inputs);
        // Pick a non-trivial leaf (preferring a branch switch node!)
        int win = tree.n - 1;
        int path[16];
        const int plen = tree.ancestor_path(win, path);
        gdn_tree_commit(cfg, chain_tree, saved, path, plen);
        for (int k = 0; k < plen; ++k) (void) gdn_decode_step(cfg, w, chain_seq, inputs[(size_t) path[k]]);
        CHECK(vec_bit_eq(chain_tree.S, chain_seq.S) && vec_bit_eq(chain_tree.conv, chain_seq.conv),
              "multi-round GDN tree verify+commit bit-identical to sequential decode()");
    }
}

// -----------------------------------------------------------------------------
// 3. Exact CPU Reference Simulation of PLE Dilated Causal Conv + Commit
// -----------------------------------------------------------------------------
static void test_ple_tree_bit_exact() {
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    constexpr int C = 32, KC = 4, D = 3, HN = (KC - 1) * D;

    std::vector<float> w((size_t) C * KC), hist0((size_t) HN * C);
    for (float & v : w) v = dist(rng);
    for (float & v : hist0) v = dist(rng);

    int32_t a[5] = {11, 12, 13, 14, 15};
    int32_t b[5] = {11, 91, 92, 93, 94};
    Q4TreeSpec tree = Q4TreeSpec::build_hybrid(10, a, 5, b, 5, 16);
    CHECK(tree.valid() && tree.n == 10, "PLE hybrid tree valid");

    std::vector<float> pn((size_t) tree.n * C), pg((size_t) tree.n * C), R_tree((size_t) tree.n * C, 0.0f);
    for (float & v : pn) v = dist(rng);
    for (float & v : pg) v = dist(rng);

    // k_ple_conv_tree mirror
    for (int c = 0; c < C; ++c) {
        for (int t = 0; t < tree.n; ++t) {
            int anc[16];
            int cur = t, d = 0;
            while (cur >= 0) { anc[d++] = cur; cur = tree.parent[cur]; }
            float y = 0.0f;
            for (int k = 0; k < KC; ++k) {
                const int back = (KC - 1 - k) * D;
                const float x = back < d ? pn[(size_t) anc[back] * C + c] : hist0[(size_t) (HN - (back - d + 1)) * C + c];
                y += w[(size_t) c * KC + k] * x;
            }
            R_tree[(size_t) t * C + c] = pg[(size_t) t * C + c] + silu_f(y);
        }
    }

    // Compare every node u against sequential PLE conv + history update along path root..u
    for (int u = 0; u < tree.n; ++u) {
        int path[16];
        const int plen = tree.ancestor_path(u, path);
        std::vector<float> hist = hist0;
        std::vector<float> R_seq(C, 0.0f);
        for (int step = 0; step < plen; ++step) {
            const int tk = path[step];
            for (int c = 0; c < C; ++c) {
                float y = 0.0f;
                for (int k = 0; k < KC; ++k) {
                    const int o = -(KC - 1 - k) * D;
                    const float x = o >= 0 ? pn[(size_t) tk * C + c] : hist[(size_t) (HN + o) * C + c];
                    y += w[(size_t) c * KC + k] * x;
                }
                R_seq[c] = pg[(size_t) tk * C + c] + silu_f(y);
            }
            // Shift hist by 1
            std::vector<float> next_h((size_t) HN * C);
            for (int c = 0; c < C; ++c) {
                for (int j = 0; j < HN - 1; ++j) next_h[(size_t) j * C + c] = hist[(size_t) (j + 1) * C + c];
                next_h[(size_t) (HN - 1) * C + c] = pn[(size_t) tk * C + c];
            }
            hist.swap(next_h);
        }
        std::vector<float> R_node(R_tree.begin() + (ptrdiff_t) u * C, R_tree.begin() + (ptrdiff_t) (u + 1) * C);
        CHECK(vec_bit_eq(R_node, R_seq), "k_ple_conv_tree output bit-identical to sequential decode()");

        // k_ple_hist_tree mirror
        std::vector<float> ho((size_t) HN * C);
        for (int c = 0; c < C; ++c) {
            for (int j = 0; j < HN; ++j) {
                const int src = plen + j;
                ho[(size_t) j * C + c] = src < HN ? hist0[(size_t) src * C + c] : pn[(size_t) path[src - HN] * C + c];
            }
        }
        CHECK(vec_bit_eq(ho, hist), "k_ple_hist_tree committed history bit-identical to sequential decode()");
    }
}

// -----------------------------------------------------------------------------
// 4. Exact CPU Reference Simulation of Dense + Sparse QSA Tree Attention + KV Compaction
// -----------------------------------------------------------------------------
static void apply_rope(std::vector<float> & v, int pos, int n_dims, float theta_scale) {
    const int half = n_dims / 2;
    std::vector<float> orig = v;
    for (int i = 0; i < half; ++i) {
        const float th = (float) pos * std::pow(theta_scale, (float) i);
        const float cs = std::cos(th), sn = std::sin(th);
        v[(size_t) i] = orig[(size_t) i] * cs - orig[(size_t) (i + half)] * sn;
        v[(size_t) (i + half)] = orig[(size_t) i] * sn + orig[(size_t) (i + half)] * cs;
    }
}

// Dense attention over keys at physical indices phys_keys[0..n_kv-1] (single head, HD dims)
static std::vector<float> attn_over_keys(const std::vector<float> & q,
                                         const std::vector<std::vector<float>> & K_buf,
                                         const std::vector<std::vector<float>> & V_buf,
                                         const std::vector<int> & phys_keys,
                                         float scale) {
    const int n_kv = (int) phys_keys.size();
    const int HD = (int) q.size();
    std::vector<float> sc((size_t) n_kv);
    float mx = -std::numeric_limits<float>::infinity();
    for (int j = 0; j < n_kv; ++j) {
        const auto & kr = K_buf[(size_t) phys_keys[(size_t) j]];
        float d = 0.0f;
        for (int i = 0; i < HD; ++i) d += q[(size_t) i] * kr[(size_t) i];
        sc[(size_t) j] = d * scale;
        if (sc[(size_t) j] > mx) mx = sc[(size_t) j];
    }
    float sum = 0.0f;
    for (int j = 0; j < n_kv; ++j) { sc[(size_t) j] = std::exp(sc[(size_t) j] - mx); sum += sc[(size_t) j]; }
    std::vector<float> out((size_t) HD, 0.0f);
    for (int j = 0; j < n_kv; ++j) {
        const auto & vr = V_buf[(size_t) phys_keys[(size_t) j]];
        for (int i = 0; i < HD; ++i) out[(size_t) i] += sc[(size_t) j] * vr[(size_t) i];
    }
    for (int i = 0; i < HD; ++i) out[(size_t) i] /= sum;
    return out;
}

// Explicit anc_mask-masked dense attention (masks non-ancestors j >= pbase to -INFINITY)
static std::vector<float> attn_masked_dense(const std::vector<float> & q,
                                            const std::vector<std::vector<float>> & K_buf,
                                            const std::vector<std::vector<float>> & V_buf,
                                            int pbase, int nt, uint16_t anc_mask, int R, float scale) {
    const int HD = (int) q.size();
    const int total = pbase + nt;
    std::vector<float> sc((size_t) total, -std::numeric_limits<float>::infinity());
    float mx = -std::numeric_limits<float>::infinity();
    for (int j = 0; j < total; ++j) {
        if (j >= pbase && (((anc_mask >> (j - pbase)) & 1u) == 0u)) continue;
        const auto & kr = K_buf[(size_t) (j % R)];
        float d = 0.0f;
        for (int i = 0; i < HD; ++i) d += q[(size_t) i] * kr[(size_t) i];
        sc[(size_t) j] = d * scale;
        if (sc[(size_t) j] > mx) mx = sc[(size_t) j];
    }
    float sum = 0.0f;
    for (int j = 0; j < total; ++j) {
        sc[(size_t) j] = sc[(size_t) j] == -std::numeric_limits<float>::infinity() ? 0.0f : std::exp(sc[(size_t) j] - mx);
        sum += sc[(size_t) j];
    }
    std::vector<float> out((size_t) HD, 0.0f);
    for (int j = 0; j < total; ++j) {
        if (sc[(size_t) j] == 0.0f) continue;
        const auto & vr = V_buf[(size_t) (j % R)];
        for (int i = 0; i < HD; ++i) out[(size_t) i] += sc[(size_t) j] * vr[(size_t) i];
    }
    for (int i = 0; i < HD; ++i) out[(size_t) i] /= sum;
    return out;
}

static std::vector<float> pool_block_key(const std::vector<std::vector<float>> & ik_buf,
                                         const std::vector<int> & member_phys,
                                         const std::vector<float> & kn,
                                         int block_pos, int n_dims, float theta_scale, float eps) {
    const int DI = (int) kn.size();
    const int P = (int) member_phys.size();
    std::vector<float> m((size_t) DI, 0.0f);
    for (int r = 0; r < P; ++r) {
        const auto & rk = ik_buf[(size_t) member_phys[(size_t) r]];
        for (int i = 0; i < DI; ++i) m[(size_t) i] += rk[(size_t) i];
    }
    for (int i = 0; i < DI; ++i) m[(size_t) i] *= 1.0f / (float) P;
    float s = 0.0f;
    for (int i = 0; i < DI; ++i) s += m[(size_t) i] * m[(size_t) i];
    const float sc = 1.0f / std::sqrt(s / DI + eps);
    for (int i = 0; i < DI; ++i) m[(size_t) i] = sc * m[(size_t) i] * kn[(size_t) i];
    apply_rope(m, block_pos, n_dims, theta_scale);
    return m;
}

static float qsa_block_score(const std::vector<float> & qi, const std::vector<float> & kp, float scale) {
    float d = 0.0f;
    for (size_t i = 0; i < qi.size(); ++i) d += qi[i] * kp[i];
    return std::fmax(d, 0.0f) * scale;
}

static std::vector<int> qsa_select_topk(const std::vector<float> & scores, int nv, int KB) {
    if (nv <= KB) {
        std::vector<int> out((size_t) nv);
        for (int i = 0; i < nv; ++i) out[(size_t) i] = i;
        return out;
    }
    std::vector<int> idx((size_t) nv);
    for (int i = 0; i < nv; ++i) idx[(size_t) i] = i;
    // Higher score first; ties broken by higher block id (exact k_qsa_topk tie-break rule!)
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        if (scores[(size_t) a] != scores[(size_t) b]) return scores[(size_t) a] > scores[(size_t) b];
        return a > b;
    });
    idx.resize((size_t) KB);
    std::sort(idx.begin(), idx.end());
    return idx;
}

static void test_attention_and_qsa_tree_bit_exact() {
    std::mt19937 rng(9001);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

    constexpr int HD = 32, DI = 16, P = 4, KB = 4;
    constexpr float eps = 1e-6f;
    const float theta_scale = std::pow(10000.0f, -2.0f / (float) HD);
    const float idx_theta_scale = std::pow(10000.0f, -2.0f / (float) DI);
    const float attn_scale = 1.0f / std::sqrt((float) HD);
    const float idx_scale = 1.0f / std::sqrt((float) DI);

    std::vector<float> kn((size_t) DI, 1.0f);
    for (float & v : kn) v = 0.8f + 0.3f * dist(rng);

    // Test multiple pbase values including pool boundary crossings (30, 31, 32, 33, 34, 35) and ring wrap (R = 48)
    const int pbases[] = {30, 31, 33, 34, 45};
    constexpr int R = 48;

    // 3-branch tree of 12 nodes with depth up to 5 (crosses 2 pool boundaries!)
    TokenTree tt;
    tt.add_root(1);
    int n1 = tt.add_child(0, 2, 0.7f);
    int n2 = tt.add_child(n1, 3, 0.7f);
    int n3 = tt.add_child(n2, 4, 0.7f);
    int n4 = tt.add_child(n3, 5, 0.7f);
    int n5 = tt.add_child(n4, 6, 0.7f);
    int b1 = tt.add_child(0, 20, 0.5f);
    int b2 = tt.add_child(b1, 21, 0.5f);
    int b3 = tt.add_child(b2, 22, 0.5f);
    int c1 = tt.add_child(n1, 30, 0.4f);
    int c2 = tt.add_child(c1, 31, 0.4f);
    int c3 = tt.add_child(b1, 40, 0.3f);
    (void) n5; (void) b3; (void) c2; (void) c3;
    Q4TreeSpec tree;
    CHECK(Q4TreeSpec::from_token_tree(tt, tree) && tree.n == 12 && tree.valid(), "12-node 3-branch QSA tree valid");

    for (int pbase : pbases) {
        // Note: R = 48, pbase <= 45 -> test ring wrap when pbase + tree.n > R!
        // Initialize committed prefix KV + ik + ip[0..nb_pre-1]
        std::vector<std::vector<float>> K_base((size_t) R, std::vector<float>(HD, 0.0f));
        std::vector<std::vector<float>> V_base((size_t) R, std::vector<float>(HD, 0.0f));
        std::vector<std::vector<float>> ik_base((size_t) R, std::vector<float>(DI, 0.0f));
        const int nb_pre = pbase / P;
        std::vector<std::vector<float>> ip_base((size_t) (pbase + tree.n) / P + 2, std::vector<float>(DI, 0.0f));

        // Note: for dense check we need all prefix rows in ring -> use R_dense = 128; for QSA ring-wrap test use R = 48 with host-KV backing for < nb_pre!
        std::vector<std::vector<float>> K_host((size_t) (pbase + tree.n), std::vector<float>(HD, 0.0f));
        std::vector<std::vector<float>> V_host((size_t) (pbase + tree.n), std::vector<float>(HD, 0.0f));
        for (int j = 0; j < pbase; ++j) {
            std::vector<float> k(HD), v(HD), ik(DI);
            for (float & x : k) x = dist(rng);
            for (float & x : v) x = dist(rng);
            for (float & x : ik) x = dist(rng);
            apply_rope(k, j, HD, theta_scale);
            K_host[(size_t) j] = k;
            V_host[(size_t) j] = v;
            K_base[(size_t) (j % R)] = k;
            V_base[(size_t) (j % R)] = v;
            ik_base[(size_t) (j % R)] = ik;
        }
        for (int b = 0; b < nb_pre; ++b) {
            std::vector<int> mem = {(b * P + 0) % R, (b * P + 1) % R, (b * P + 2) % R, (b * P + 3) % R};
            ip_base[(size_t) b] = pool_block_key(ik_base, mem, kn, b * P, DI, idx_theta_scale, eps);
        }

        // Raw per-node Q, K, V, q_idx, k_idx before RoPE
        std::vector<std::vector<float>> q_raw((size_t) tree.n, std::vector<float>(HD));
        std::vector<std::vector<float>> k_raw((size_t) tree.n, std::vector<float>(HD));
        std::vector<std::vector<float>> v_raw((size_t) tree.n, std::vector<float>(HD));
        std::vector<std::vector<float>> qi_raw((size_t) tree.n, std::vector<float>(DI));
        std::vector<std::vector<float>> ki_raw((size_t) tree.n, std::vector<float>(DI));
        for (int c = 0; c < tree.n; ++c) {
            for (float & x : q_raw[(size_t) c]) x = dist(rng);
            for (float & x : k_raw[(size_t) c]) x = dist(rng);
            for (float & x : v_raw[(size_t) c]) x = dist(rng);
            for (float & x : qi_raw[(size_t) c]) x = dist(rng);
            for (float & x : ki_raw[(size_t) c]) x = dist(rng);
        }

        // ---- Tree Verify Prep (k_attn_prep_tree + k_idx_raw) ----
        // Dense buffer (R_dense = 128, no wrap) and Ring buffer (R = 48, wraps when pbase = 45!)
        constexpr int RD = 128;
        std::vector<std::vector<float>> K_tree_d((size_t) RD, std::vector<float>(HD, 0.0f));
        std::vector<std::vector<float>> V_tree_d((size_t) RD, std::vector<float>(HD, 0.0f));
        for (int j = 0; j < pbase; ++j) { K_tree_d[(size_t) j] = K_host[(size_t) j]; V_tree_d[(size_t) j] = V_host[(size_t) j]; }
        std::vector<std::vector<float>> K_tree_r = K_base, V_tree_r = V_base, ik_tree_r = ik_base;

        std::vector<std::vector<float>> q_tree((size_t) tree.n);
        std::vector<std::vector<float>> qi_tree((size_t) tree.n);
        for (int c = 0; c < tree.n; ++c) {
            q_tree[(size_t) c] = q_raw[(size_t) c];
            apply_rope(q_tree[(size_t) c], pbase + tree.depth[c], HD, theta_scale);
            std::vector<float> k_rot = k_raw[(size_t) c];
            apply_rope(k_rot, pbase + tree.depth[c], HD, theta_scale);
            K_tree_d[(size_t) (pbase + c)] = k_rot;
            V_tree_d[(size_t) (pbase + c)] = v_raw[(size_t) c];
            K_tree_r[(size_t) ((pbase + c) % R)] = k_rot;
            V_tree_r[(size_t) ((pbase + c) % R)] = v_raw[(size_t) c];
            ik_tree_r[(size_t) ((pbase + c) % R)] = ki_raw[(size_t) c];
            qi_tree[(size_t) c] = qi_raw[(size_t) c];
            apply_rope(qi_tree[(size_t) c], pbase + tree.depth[c], DI, idx_theta_scale);
        }

        // Verify EVERY node u for BOTH Dense and Sparse QSA against sequential decode()!
        for (int u = 0; u < tree.n; ++u) {
            int path[16];
            const int plen = tree.ancestor_path(u, path);

            // Sequential decode reference along path[0..plen-1]
            std::vector<std::vector<float>> K_seq = K_host, V_seq = V_host;
            std::vector<std::vector<float>> ik_seq((size_t) (pbase + plen), std::vector<float>(DI));
            for (int j = 0; j < pbase; ++j) ik_seq[(size_t) j] = ik_base[(size_t) (j % R)];
            std::vector<std::vector<float>> ip_seq = ip_base;
            std::vector<float> seq_dense_out, seq_qsa_out;
            for (int s = 0; s < plen; ++s) {
                const int node = path[s];
                const int pos = pbase + s;
                std::vector<float> q_s = q_raw[(size_t) node];
                apply_rope(q_s, pos, HD, theta_scale);
                std::vector<float> k_s = k_raw[(size_t) node];
                apply_rope(k_s, pos, HD, theta_scale);
                K_seq[(size_t) pos] = k_s;
                V_seq[(size_t) pos] = v_raw[(size_t) node];
                ik_seq[(size_t) pos] = ki_raw[(size_t) node];
                if ((pos + 1) % P == 0) {
                    const int b = pos / P;
                    std::vector<int> mem = {b * P + 0, b * P + 1, b * P + 2, b * P + 3};
                    ip_seq[(size_t) b] = pool_block_key(ik_seq, mem, kn, b * P, DI, idx_theta_scale, eps);
                }
                if (s == plen - 1) {
                    // Dense sequential
                    std::vector<int> keys((size_t) (pos + 1));
                    for (int j = 0; j <= pos; ++j) keys[(size_t) j] = j;
                    seq_dense_out = attn_over_keys(q_s, K_seq, V_seq, keys, attn_scale);

                    // Sparse QSA sequential
                    std::vector<float> qi_s = qi_raw[(size_t) node];
                    apply_rope(qi_s, pos, DI, idx_theta_scale);
                    const int nv = (pos + 1) / P;
                    std::vector<float> sc((size_t) nv);
                    for (int b = 0; b < nv; ++b) sc[(size_t) b] = qsa_block_score(qi_s, ip_seq[(size_t) b], idx_scale);
                    const std::vector<int> picked = qsa_select_topk(sc, nv, KB);
                    std::vector<int> qsa_keys;
                    for (int b : picked) for (int r = 0; r < P; ++r) qsa_keys.push_back(b * P + r);
                    for (int r = 0; r < (pos + 1) % P; ++r) qsa_keys.push_back(nv * P + r);
                    seq_qsa_out = attn_over_keys(q_s, K_seq, V_seq, qsa_keys, attn_scale);
                }
            }

            // (a) k_attn_split_tree mirror (spath from anc_mask) -> 0-ULP bit-exact!
            int spath[16];
            int spn = 0;
            for (int c = 0; c < 16; ++c) if ((tree.anc_mask[u] >> c) & 1u) spath[spn++] = c;
            CHECK(spn == plen, "popcount(anc_mask) == depth + 1");
            std::vector<int> tree_dense_keys((size_t) (pbase + plen));
            for (int lp = 0; lp < pbase + plen; ++lp)
                tree_dense_keys[(size_t) lp] = lp < pbase ? lp : (pbase + spath[lp - pbase]);
            const std::vector<float> tree_dense_out = attn_over_keys(q_tree[(size_t) u], K_tree_d, V_tree_d, tree_dense_keys, attn_scale);
            CHECK(vec_bit_eq(tree_dense_out, seq_dense_out), "k_attn_split_tree bit-identical to sequential decode()");

            // (b) Explicit anc_mask-masked dense attention -> mathematically identical (bit-identical here too!)
            const std::vector<float> masked_out = attn_masked_dense(q_tree[(size_t) u], K_tree_d, V_tree_d, pbase, tree.n, tree.anc_mask[u], RD, attn_scale);
            CHECK(vec_bit_eq(masked_out, seq_dense_out), "explicit anc_mask masked dense attention matches sequential decode()");

            // (c) Sparse QSA tree mirror (k_qsa_score_pre + k_idx_pool_score_tree + k_qsa_topk_tree + k_attn_sel_tree)
            const int nv_q = (pbase + tree.depth[u] + 1) / P;
            std::vector<float> sc_tree((size_t) nv_q, 0.0f);
            for (int b = 0; b < nb_pre; ++b) sc_tree[(size_t) b] = qsa_block_score(qi_tree[(size_t) u], ip_base[(size_t) b], idx_scale);
            for (int b = nb_pre; b < nv_q; ++b) {
                std::vector<int> mem(P);
                for (int r = 0; r < P; ++r) {
                    const int ltok = b * P + r;
                    const int phys = ltok < pbase ? ltok : (pbase + spath[ltok - pbase]);
                    mem[(size_t) r] = phys % R;
                }
                const std::vector<float> kp = pool_block_key(ik_tree_r, mem, kn, b * P, DI, idx_theta_scale, eps);
                sc_tree[(size_t) b] = qsa_block_score(qi_tree[(size_t) u], kp, idx_scale);
            }
            const std::vector<int> picked_tree = qsa_select_topk(sc_tree, nv_q, KB);
            // Resolve cells: id < nb_pre from K_host (backing store), id >= nb_pre from ring K_tree_r
            std::vector<std::vector<float>> K_sel_src, V_sel_src;
            std::vector<int> sel_idx;
            auto push_cell = [&](int id, int r) {
                const int idx_pos = (int) K_sel_src.size();
                if (id < nb_pre) {
                    K_sel_src.push_back(K_host[(size_t) (id * P + r)]);
                    V_sel_src.push_back(V_host[(size_t) (id * P + r)]);
                } else {
                    const int ltk = id * P + r;
                    const int phys = ltk < pbase ? ltk : (pbase + spath[ltk - pbase]);
                    K_sel_src.push_back(K_tree_r[(size_t) (phys % R)]);
                    V_sel_src.push_back(V_tree_r[(size_t) (phys % R)]);
                }
                sel_idx.push_back(idx_pos);
            };
            for (int b : picked_tree) for (int r = 0; r < P; ++r) push_cell(b, r);
            for (int r = 0; r < (pbase + tree.depth[u] + 1) % P; ++r) push_cell(nv_q, r);
            const std::vector<float> tree_qsa_out = attn_over_keys(q_tree[(size_t) u], K_sel_src, V_sel_src, sel_idx, attn_scale);
            CHECK(vec_bit_eq(tree_qsa_out, seq_qsa_out), "sparse QSA tree attention bit-identical to sequential decode()");

            // (d) KV + ik compaction & ip rebuild along winning path -> bit-identical to sequential K_seq, V_seq, ik_seq, ip_seq!
            std::vector<std::vector<float>> K_cmp = K_tree_r, V_cmp = V_tree_r, ik_cmp = ik_tree_r, ip_cmp = ip_base;
            for (int k = 0; k < plen; ++k) {
                if (path[k] != k) {
                    const int src_r = (pbase + path[k]) % R;
                    const int dst_r = (pbase + k) % R;
                    K_cmp[(size_t) dst_r] = K_cmp[(size_t) src_r];
                    V_cmp[(size_t) dst_r] = V_cmp[(size_t) src_r];
                    ik_cmp[(size_t) dst_r] = ik_cmp[(size_t) src_r];
                }
            }
            const int j0 = pbase / P, j1 = (pbase + plen) / P;
            for (int b = j0; b < j1; ++b) {
                std::vector<int> mem = {(b * P + 0) % R, (b * P + 1) % R, (b * P + 2) % R, (b * P + 3) % R};
                ip_cmp[(size_t) b] = pool_block_key(ik_cmp, mem, kn, b * P, DI, idx_theta_scale, eps);
            }
            for (int k = 0; k < plen; ++k) {
                const int pos = pbase + k;
                CHECK(vec_bit_eq(K_cmp[(size_t) (pos % R)], K_seq[(size_t) pos]), "compacted K row bit-identical to sequential");
                CHECK(vec_bit_eq(V_cmp[(size_t) (pos % R)], V_seq[(size_t) pos]), "compacted V row bit-identical to sequential");
                CHECK(vec_bit_eq(ik_cmp[(size_t) (pos % R)], ik_seq[(size_t) pos]), "compacted ik row bit-identical to sequential");
            }
            for (int b = j0; b < j1; ++b) {
                CHECK(vec_bit_eq(ip_cmp[(size_t) b], ip_seq[(size_t) b]), "rebuilt QSA pooled key ip bit-identical to sequential");
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 5. DFlash-2 top-K extraction, Hybrid MTP+Lookup tree & greedy verification
// -----------------------------------------------------------------------------
static void test_dflash_and_hybrid_builders() {
    constexpr int P = 7, TOP = 16, K = 3;
    int32_t top_ids[P * TOP];
    float top_vals[P * TOP];
    for (int r = 0; r < P; ++r) {
        for (int c = 0; c < TOP; ++c) {
            top_ids[r * TOP + c] = 500 + r * 32 + c;
            top_vals[r * TOP + c] = 100.0f - (float) c * 0.7f; // large offset tests numerical stability
        }
    }
    int32_t out_ids[P * K];
    float out_probs[P * K];
    q4_dfl_topk_probs(top_ids, top_vals, P, TOP, K, out_ids, out_probs);
    for (int r = 0; r < P; ++r) {
        float sum_k = 0.0f;
        for (int k = 0; k < K; ++k) {
            CHECK(out_ids[r * K + k] == top_ids[r * TOP + k], "dfl_topk id preserved");
            CHECK(out_probs[r * K + k] > 0.0f && out_probs[r * K + k] <= 1.0f, "dfl_topk prob in (0,1]");
            if (k > 0) CHECK(out_probs[r * K + k] < out_probs[r * K + k - 1], "dfl_topk probs strictly descending");
            sum_k += out_probs[r * K + k];
        }
        CHECK(sum_k > 0.5f && sum_k < 1.0f, "top-3 probability mass reasonable");
    }

    Q4TreeSpec dtree = Q4TreeSpec::from_dflash_topk(42, out_ids, out_probs, P, K, 16);
    CHECK(dtree.valid() && dtree.n == 16 && !dtree.is_linear(), "DFlash-2 16-node multi-branch tree valid");
    CHECK(dtree.n_forks >= 1 && dtree.n_forks <= Q4TreeSpec::MAX_FORKS, "DFlash-2 tree has valid fork count");

    // Hybrid MTP (Branch A) + Lookup/RepoIndex (Branch B) disagreement test:
    // Shared prefix: [101, 102]; Branch A continues [201, 202, 203]; Branch B continues [301, 302, 303, 304].
    // Target agrees with Branch B -> ALL 6 tokens accepted in ONE pass!
    const int32_t mtp_branch[5] = {101, 102, 201, 202, 203};
    const int32_t lkp_branch[6] = {101, 102, 301, 302, 303, 304};
    Q4TreeSpec htree = Q4TreeSpec::build_hybrid(100, mtp_branch, 5, lkp_branch, 6, 16);
    CHECK(htree.valid() && htree.n == 10 && htree.n_forks == 1, "hybrid MTP+Lookup tree valid with 1 fork");

    // Construct target argmax matching root -> 101 -> 102 -> 301 -> 302 -> 303 -> 304 -> bonus 999
    TokenTree htt = htree.to_token_tree();
    std::vector<int32_t> argmax((size_t) htree.n, 999);
    const int32_t want[7] = {101, 102, 301, 302, 303, 304, 999};
    int cur = 0;
    for (int step = 0; step < 6; ++step) {
        argmax[(size_t) cur] = want[step];
        cur = htree.find_child(cur, want[step]);
        CHECK(cur > 0, "hybrid tree contains lookup winning path");
    }
    argmax[(size_t) cur] = want[6];
    const TreeVerifyResult vr = verify_tree_greedy(htt, argmax.data());
    CHECK(vr.n_accepted == 6 && vr.n_nodes == 7 && vr.bonus_token == 999, "hybrid tree accepts full 6-token Lookup branch despite MTP disagreement");
    CHECK(htree.valid_path(vr.accepted_nodes, vr.n_nodes), "verified accepted_nodes is valid Q4TreeSpec commit path");
}

// -----------------------------------------------------------------------------
// 6. Environment variable parsing & validation
// -----------------------------------------------------------------------------
static void test_env_parsing() {
    {
        const Q4TreeEnv e = Q4TreeEnv::parse(nullptr, nullptr, nullptr);
        CHECK(!e.enabled && e.width == 0 && e.branch_k == 3, "env defaults: G9_Q4_TREE=0, W=0, K=3");
    }
    {
        const Q4TreeEnv e = Q4TreeEnv::parse("1", "12", "4");
        CHECK(e.enabled && e.width == 12 && e.branch_k == 4, "env explicit valid values");
    }
    {
        const Q4TreeEnv e = Q4TreeEnv::parse("0", "1", "0");
        CHECK(!e.enabled && e.width == 2 && e.branch_k == 1, "env lower clamps: W->2, K->1");
    }
    {
        const Q4TreeEnv e = Q4TreeEnv::parse("1", "99", "99");
        CHECK(e.enabled && e.width == 16 && e.branch_k == 4, "env upper clamps: W->16, K->4");
    }
    {
        const Q4TreeEnv e = Q4TreeEnv::parse("1", "0", "2");
        CHECK(e.enabled && e.width == 0 && e.branch_k == 2, "env W=0 stays adaptive (0)");
    }
    {
        const Q4TreeEnv e = Q4TreeEnv::parse("", "-5", "-2");
        CHECK(!e.enabled && e.width == 0 && e.branch_k == 1, "env empty/negative handled cleanly");
    }
}

// -----------------------------------------------------------------------------
// 7. Wave 26 Track C: Q4TreeCfg, Q4HybridTreeBuilder, Q4TreeStats, 10k+ random stress & sampled verification
// -----------------------------------------------------------------------------
static void test_q4_tree_runner_cfg_and_builders() {
    // 7a. Q4TreeCfg parsing, clamping, and adaptive effective_width bucketing
    {
        const Q4TreeCfg c = Q4TreeCfg::parse(nullptr, nullptr, nullptr, nullptr, nullptr);
        CHECK(!c.enabled && c.hybrid && c.width == 0 && c.branch_k == 3 && c.max_forks == 3,
              "Q4TreeCfg defaults");
        CHECK(c.effective_width(0.1f, false) == 8, "adaptive low-accept width buckets to 8");
        CHECK(c.effective_width(0.95f, false) == 12, "adaptive high-accept width without lookup buckets to 12");
        CHECK(c.effective_width(0.95f, true) == 16, "adaptive high-accept width with lookup buckets to 16");
    }
    {
        const Q4TreeCfg c = Q4TreeCfg::parse("1", "14", "4", "0", "0.05");
        CHECK(c.enabled && !c.hybrid && c.width == 14 && c.branch_k == 4 && std::fabs(c.min_prob - 0.05f) < 1e-6f,
              "Q4TreeCfg explicit parse");
        CHECK(c.effective_width(0.1f, true) == 14, "fixed width overrides adaptive");
    }
    {
        Q4TreeCfg c = Q4TreeCfg::parse("1", "99", "9", "1", "2.0");
        c.max_forks = 99;
        c.clamp();
        CHECK(c.width == 16 && c.branch_k == 4 && c.max_forks == 3 && c.min_prob <= 0.95f,
              "Q4TreeCfg upper clamps enforce <= 16 nodes and <= 3 fork points");
    }

    // 7b. DFlash-2 + Lookup hybrid builder + greedy recovery telemetry
    {
        Q4TreeCfg cfg = Q4TreeCfg::parse("1", "16", "3", "1", "0.01");
        Q4HybridTreeBuilder builder(cfg);
        constexpr int P = 7, K = 3;
        int32_t ids[P * K];
        float probs[P * K];
        for (int r = 0; r < P; ++r) {
            ids[r * K + 0] = 100 + r * 10 + 0; probs[r * K + 0] = 0.55f;
            ids[r * K + 1] = 100 + r * 10 + 1; probs[r * K + 1] = 0.30f;
            ids[r * K + 2] = 100 + r * 10 + 2; probs[r * K + 2] = 0.15f;
        }
        // Lookup Branch B shares first token (100) then diverges [801, 802, 803, 804]
        const int32_t lk[5] = {100, 801, 802, 803, 804};
        const Q4TreeBuildResult built = builder.build_dflash(50, ids, probs, P, K, lk, 5);
        CHECK(built.valid(), "DFlash+Lookup hybrid tree valid");
        CHECK(built.spec.n <= 16 && built.spec.n_forks <= 3 && built.fork_points <= 3,
              "DFlash+Lookup invariants (n<=16, n_forks<=3, fork_points<=3)");
        CHECK(built.has_lookup() && built.lookup_grafted == 4, "DFlash+Lookup grafted 4 new lookup nodes");

        // Verify node alignment between spec and tt
        for (int i = 0; i < built.spec.n; ++i) {
            CHECK(built.tt.tok[i] == built.spec.tokens[i], "tt.tok aligned with spec.tokens");
            CHECK(built.tt.parent[i] == built.spec.parent[i], "tt.parent aligned with spec.parent");
            CHECK(built.tt.depth[i] == built.spec.depth[i], "tt.depth aligned with spec.depth");
            CHECK(built.tt.mask[i] == (uint32_t) built.spec.anc_mask[i], "tt.mask aligned with spec.anc_mask");
        }

        // Target agrees with Lookup branch: 50 -> 100 -> 801 -> 802 -> 803 -> 804 -> bonus 777
        std::vector<int32_t> argmax((size_t) built.spec.n, 777);
        int cur = 0;
        for (int s = 0; s < 5; ++s) {
            argmax[(size_t) cur] = lk[s];
            cur = built.spec.find_child(cur, lk[s]);
            CHECK(cur > 0, "lookup node present in DFS-reordered Q4TreeSpec");
        }
        argmax[(size_t) cur] = 777;
        const Q4TreeVerifyOut ver = Q4HybridTreeBuilder::verify_greedy(built, argmax.data());
        CHECK(ver.res.n_accepted == 5 && ver.res.n_nodes == 6 && ver.res.bonus_token == 777,
              "DFlash+Lookup greedy verify recovers full 5-token lookup branch");
        CHECK(ver.alt_recovered && ver.lookup_recovered, "DFlash+Lookup telemetry detects alt + lookup recovery");
        CHECK(built.spec.valid_path(ver.res.accepted_nodes, ver.res.n_nodes), "verified path valid for commit_tree");

        builder.stats.record_cycle(built, ver, 1.2, 6.5, 0.3);
        CHECK(builder.stats.cycles == 1 && builder.stats.alt_recoveries == 1 && builder.stats.lookup_recoveries == 1 &&
              builder.stats.total_emitted == 6 && builder.stats.hybrid_cycles == 1,
              "Q4TreeStats records cycle telemetry accurately");
    }

    // 7c. MTP linear chain + top-2 alt forks + Lookup Branch B
    {
        Q4TreeCfg cfg = Q4TreeCfg::parse("1", "16", "3", "1", "0.01");
        Q4HybridTreeBuilder builder(cfg);
        Q4MtpStepCand steps[4];
        steps[0] = Q4MtpStepCand::from_top2_logits(200, 10.0f, 201, 9.6f);  // close top-2 -> forks!
        steps[1] = Q4MtpStepCand::from_top2_logits(210, 10.0f, 211, 9.5f);  // close top-2 -> forks!
        steps[2] = Q4MtpStepCand::from_top2_logits(220, 10.0f, 221, 3.0f);  // confident -> no alt fork
        steps[3] = Q4MtpStepCand::from_top2_logits(230, 10.0f, 231, 9.7f);
        const int32_t lk[5] = {200, 901, 902, 903, 904};
        const Q4TreeBuildResult built = builder.build_mtp(10, steps, 4, lk, 5);
        CHECK(built.valid() && built.spec.n <= 16 && built.spec.n_forks <= 3 && built.fork_points <= 3,
              "MTP+Alt+Lookup tree valid and respects <= 3 fork points");
        CHECK(built.has_lookup(), "MTP+Alt+Lookup grafted lookup branch");

        // Test 1: target takes top-2 alternative at root (201) -> alt_recovered = true, lookup_recovered = false
        std::vector<int32_t> argmax_alt((size_t) built.spec.n, 555);
        argmax_alt[0] = 201;
        const int alt_node = built.spec.find_child(0, 201);
        CHECK(alt_node > 0 && !built.is_primary[alt_node], "MTP top-2 alt child present and non-primary");
        const Q4TreeVerifyOut v_alt = Q4HybridTreeBuilder::verify_greedy(built, argmax_alt.data());
        CHECK(v_alt.res.n_accepted == 1 && v_alt.res.bonus_token == 555 && v_alt.alt_recovered && !v_alt.lookup_recovered,
              "MTP top-2 alt fork recovered");

        // Test 2: target takes Lookup branch (200 -> 901 -> 902 -> 903 -> 904 -> bonus 666)
        std::vector<int32_t> argmax_lk((size_t) built.spec.n, 666);
        int cur = 0;
        for (int s = 0; s < 5; ++s) {
            argmax_lk[(size_t) cur] = lk[s];
            cur = built.spec.find_child(cur, lk[s]);
            CHECK(cur > 0, "MTP hybrid lookup node present");
        }
        const Q4TreeVerifyOut v_lk = Q4HybridTreeBuilder::verify_greedy(built, argmax_lk.data());
        CHECK(v_lk.res.n_accepted == 5 && v_lk.res.bonus_token == 666 && v_lk.alt_recovered && v_lk.lookup_recovered,
              "MTP hybrid lookup branch recovered");
    }
}

static void test_q4_tree_runner_10k_random_invariants() {
    std::mt19937 rng(2603);
    int total_tested = 0;
    int max_forks_observed = 0;
    int max_fp_observed = 0;
    int hybrid_hits = 0;

    // 6,000 random DFlash-2 (+ optional Lookup) distributions
    for (int trial = 0; trial < 6000; ++trial) {
        Q4TreeCfg cfg;
        cfg.enabled = true;
        cfg.hybrid = (trial % 3) != 0;
        cfg.width = 2 + (int) (rng() % 15);        // [2..16]
        cfg.branch_k = 1 + (int) (rng() % 4);      // [1..4]
        cfg.max_forks = 1 + (int) (rng() % 3);     // [1..3]
        cfg.min_prob = (trial % 4 == 0) ? 0.0f : 0.01f * (float) (rng() % 10);
        Q4HybridTreeBuilder builder(cfg);

        const int P = 1 + (int) (rng() % 7);
        const int K = cfg.branch_k;
        std::vector<int32_t> ids((size_t) P * K);
        std::vector<float> probs((size_t) P * K);
        for (int r = 0; r < P; ++r) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                ids[(size_t) r * K + k] = 100 + r * 20 + k;
                const float w = 0.05f + (float) (rng() % 1000) / 1000.0f;
                probs[(size_t) r * K + k] = w;
                sum += w;
            }
            for (int k = 0; k < K; ++k) probs[(size_t) r * K + k] /= sum;
        }
        std::vector<int32_t> lk;
        if (cfg.hybrid && (rng() % 2 == 0)) {
            const int n_lk = 1 + (int) (rng() % 12);
            const int share = (int) (rng() % (unsigned) std::min(P + 1, 4));
            for (int i = 0; i < n_lk; ++i) {
                if (i < share) lk.push_back(ids[(size_t) i * K]);
                else if (i == n_lk - 1 && (rng() % 7 == 0)) lk.push_back(-1); // negative sentinel safety test
                else lk.push_back(5000 + i);
            }
        }
        const Q4TreeBuildResult built = builder.build_dflash(1, ids.data(), probs.data(), P, K,
                                                             lk.empty() ? nullptr : lk.data(), (int) lk.size());
        if (!built.valid() || built.spec.n > cfg.width || built.spec.n_forks > 3 || built.fork_points > cfg.max_forks) {
            CHECK(false, "10k DFlash random invariant violated");
            return;
        }
        if (built.spec.n_forks > max_forks_observed) max_forks_observed = built.spec.n_forks;
        if (built.fork_points > max_fp_observed) max_fp_observed = built.fork_points;
        if (built.has_lookup()) ++hybrid_hits;
        ++total_tested;
    }

    // 6,000 random MTP (+ top-2 alt forks + optional Lookup) distributions
    for (int trial = 0; trial < 6000; ++trial) {
        Q4TreeCfg cfg;
        cfg.enabled = true;
        cfg.hybrid = (trial % 2) == 0;
        cfg.width = 2 + (int) (rng() % 15);
        cfg.max_forks = 1 + (int) (rng() % 3);
        cfg.mtp_alt_forks = (int) (rng() % 4);
        cfg.mtp_alt_min_prob = 0.05f;
        cfg.min_prob = 0.0f;
        Q4HybridTreeBuilder builder(cfg);

        const int ns = 1 + (int) (rng() % 7);
        std::vector<Q4MtpStepCand> steps((size_t) ns);
        for (int d = 0; d < ns; ++d) {
            const float v0 = 10.0f;
            const float v1 = 10.0f - (float) (rng() % 60) * 0.1f;
            steps[(size_t) d] = Q4MtpStepCand::from_top2_logits(200 + d * 10, v0, 200 + d * 10 + 1, v1);
        }
        std::vector<int32_t> lk;
        if (cfg.hybrid && (rng() % 2 == 0)) {
            const int n_lk = 1 + (int) (rng() % 10);
            const int share = (int) (rng() % (unsigned) std::min(ns + 1, 3));
            for (int i = 0; i < n_lk; ++i) {
                lk.push_back(i < share ? steps[(size_t) i].tok0 : (7000 + i));
            }
        }
        const Q4TreeBuildResult built = builder.build_mtp(2, steps.data(), ns,
                                                          lk.empty() ? nullptr : lk.data(), (int) lk.size());
        if (!built.valid() || built.spec.n > cfg.width || built.spec.n_forks > 3 || built.fork_points > cfg.max_forks) {
            CHECK(false, "10k MTP random invariant violated");
            return;
        }
        if (built.spec.n_forks > max_forks_observed) max_forks_observed = built.spec.n_forks;
        if (built.fork_points > max_fp_observed) max_fp_observed = built.fork_points;
        if (built.has_lookup()) ++hybrid_hits;
        ++total_tested;
    }

    CHECK(total_tested == 12000, "ran 12,000 random DFlash+MTP hybrid tree builds");
    CHECK(max_forks_observed <= 3 && max_fp_observed <= 3, "all 12,000 trees respect <= 3 fork points & <= 3 LIFO stack depth");
    CHECK(hybrid_hits > 1000, "hybrid lookup branches grafted across random trials");
}

static void test_q4_tree_runner_sampled_lossless() {
    // Verify lossless SpecInfer tree rejection sampling via Q4HybridTreeBuilder::verify_sampled_logits
    // on a branching 8-node DFlash+Lookup tree (small vocab V = 6).
    constexpr int V = 6;
    Q4TreeCfg cfg = Q4TreeCfg::parse("1", "8", "2", "1", "0.01");
    Q4HybridTreeBuilder builder(cfg);
    const int32_t ids[3 * 2] = {1, 2, 3, 4, 5, 0};
    const float probs[3 * 2] = {0.55f, 0.35f, 0.60f, 0.30f, 0.70f, 0.20f};
    const int32_t lk[3] = {0, 4, 2};
    const Q4TreeBuildResult built = builder.build_dflash(0, ids, probs, 3, 2, lk, 3);
    CHECK(built.valid() && built.spec.n >= 5, "sampled verification tree valid");

    // Fixed target logits at root (node 0) and children
    const float root_logits[V] = {1.2f, 2.0f, 1.5f, 0.4f, 0.9f, -0.3f};
    std::vector<float> logits((size_t) built.spec.n * V, 0.0f);
    for (int u = 0; u < built.spec.n; ++u) {
        for (int v = 0; v < V; ++v) logits[(size_t) u * V + v] = root_logits[(v + u) % V];
    }

    // Exact greedy via verify_sampled_logits with temperature = 0.0f
    uint64_t rng_g = 12345ull;
    const Q4TreeVerifyOut vg_s = Q4HybridTreeBuilder::verify_sampled_logits(built, logits.data(), V, 0.0f, rng_g);
    const Q4TreeVerifyOut vg_d = Q4HybridTreeBuilder::verify_greedy_logits(built, logits.data(), V);
    CHECK(vg_s.res.n_accepted == vg_d.res.n_accepted && vg_s.res.bonus_token == vg_d.res.bonus_token &&
          vg_s.res.last_node == vg_d.res.last_node,
          "verify_sampled_logits(temp=0) matches verify_greedy_logits exactly");

    // Exact target marginal distribution at root (temp = 0.9f) over 60,000 draws
    constexpr float temp = 0.9f;
    double ref_p[V] = {};
    double z = 0.0;
    for (int v = 0; v < V; ++v) { ref_p[v] = std::exp((double) root_logits[v] / (double) temp); z += ref_p[v]; }
    for (int v = 0; v < V; ++v) ref_p[v] /= z;

    int counts[V] = {};
    constexpr int TRIALS = 60000;
    uint64_t rng_state = 0xDEADBEEFCAFE1234ull;
    int any_alt = 0;
    for (int t = 0; t < TRIALS; ++t) {
        const Q4TreeVerifyOut vo = Q4HybridTreeBuilder::verify_sampled_logits(built, logits.data(), V, temp, rng_state);
        const int32_t first_tok = vo.res.n_accepted > 0 ? vo.res.accepted_tokens[0] : vo.res.bonus_token;
        CHECK(first_tok >= 0 && first_tok < V, "sampled first token in [0, V)");
        ++counts[first_tok];
        if (vo.alt_recovered) ++any_alt;
    }
    double max_err = 0.0;
    for (int v = 0; v < V; ++v) {
        const double emp = (double) counts[v] / (double) TRIALS;
        max_err = std::max(max_err, std::fabs(emp - ref_p[v]));
    }
    CHECK(max_err < 0.01, "sampled tree verification matches exact target distribution (max |err| < 0.01)");
    CHECK(any_alt > 1000, "sampled tree verification recovers alternative branches");
}

int main() {
    test_tree_spec_invariants();
    test_gdn_tree_bit_exact();
    test_ple_tree_bit_exact();
    test_attention_and_qsa_tree_bit_exact();
    test_dflash_and_hybrid_builders();
    test_env_parsing();
    test_q4_tree_runner_cfg_and_builders();
    test_q4_tree_runner_10k_random_invariants();
    test_q4_tree_runner_sampled_lossless();
    std::printf("test_qwen4_tree: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
