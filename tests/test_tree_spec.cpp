// Unit tests for src/core/tree_spec.h (reusable C++17 token-tree speculation core, zero HIP).
// Build: clang++ -std=c++17 -O2 -Wall -Wextra -Isrc/core tests/test_tree_spec.cpp -o /tmp/test_tree_spec
#include "tree_spec.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

using namespace g9;

static int checks = 0, fails = 0;
#define CHECK(x) do { ++checks; if (!(x)) { ++fails; printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); } } while (0)

static void test_tree_invariants() {
    TokenTree t;
    CHECK(t.n == 0 && !t.valid());
    CHECK(t.add_root(100) == 0);
    CHECK(t.n == 1 && t.valid() && t.mask[0] == 1u && t.depth[0] == 0 && t.parent[0] == -1);

    const int c1 = t.add_child(0, 10, 0.8f);
    const int c2 = t.add_child(0, 20, 0.15f);
    const int c3 = t.add_child(c1, 30, 0.5f);
    CHECK(c1 == 1 && c2 == 2 && c3 == 3);
    CHECK(t.valid());
    // Duplicate sibling rejected, negative token rejected, out-of-range parent rejected
    CHECK(t.add_child(0, 10, 0.9f) == -1);
    CHECK(t.add_child(0, -1, 0.9f) == -1);
    CHECK(t.add_child(99, 5, 0.5f) == -1);

    // Causal ancestor masks
    CHECK(t.mask[0] == 0b0001u);
    CHECK(t.mask[1] == 0b0011u);
    CHECK(t.mask[2] == 0b0101u);
    CHECK(t.mask[3] == 0b1011u);
    CHECK(t.attends(3, 0) && t.attends(3, 1) && !t.attends(3, 2) && t.attends(3, 3));
    CHECK(!t.attends(2, 1) && t.attends(2, 0) && t.attends(2, 2));
    CHECK(!t.is_leaf(0) && !t.is_leaf(1) && t.is_leaf(2) && t.is_leaf(3));

    // Expected accepted tokens = 0.8 + 0.15 + (0.8 * 0.5) = 1.35
    CHECK(std::fabs(t.expected_draft_tokens() - 1.35f) < 1e-5f);
    CHECK(std::fabs(t.expected_total_tokens() - 2.35f) < 1e-5f);
    CHECK(t.max_depth() == 2);

    // Capacity clamp at MAX_NODES = 24
    TokenTree full;
    full.add_root(0);
    int cur = 0;
    for (int i = 1; i < 30; ++i) {
        const int id = full.add_child(cur, i, 0.9f);
        if (i < TokenTree::MAX_NODES) {
            CHECK(id == i);
            cur = id;
        } else {
            CHECK(id == -1);
        }
    }
    CHECK(full.n == TokenTree::MAX_NODES && full.valid());
}

// Brute-force optimal N-node rooted subtree over a small full tree (M <= 18) for optimality verification
static double brute_optimal_sum(const TokenTree & full, int max_nodes) {
    const int M = full.n;
    double best = 0.0;
    const uint32_t lim = 1u << M;
    for (uint32_t mask = 1u; mask < lim; mask += 2u) { // bit 0 (root) always included
        if (__builtin_popcount(mask) > max_nodes) continue;
        bool closed = true;
        double sum = 0.0;
        for (int i = 0; i < M; ++i) {
            if (!((mask >> i) & 1u)) continue;
            if (i > 0 && !((mask >> full.parent[i]) & 1u)) {
                closed = false;
                break;
            }
            sum += (double) full.prob[i];
        }
        if (closed && sum > best) best = sum;
    }
    return best;
}

static void test_build_optimal_tree() {
    // 1. Compare build_optimal_tree against exhaustive brute-force and Tree-Knapsack DP on a 3-level binary tree (15 nodes)
    const std::vector<std::vector<TreeCand>> pos3 = {
        {{10, 0.65f}, {11, 0.30f}},
        {{20, 0.70f}, {21, 0.25f}},
        {{30, 0.60f}, {31, 0.35f}},
    };
    const TokenTree full15 = build_optimal_tree(0, pos3, 15);
    CHECK(full15.n == 15 && full15.valid());

    for (int N : {4, 6, 8, 12}) {
        const TokenTree opt = build_optimal_tree(0, pos3, N);
        const TokenTree dp  = select_optimal_subtree(full15, N);
        const double bf     = brute_optimal_sum(full15, N);
        CHECK(opt.n == N && opt.valid());
        CHECK(dp.n == N && dp.valid());
        CHECK(std::fabs((double) opt.expected_total_tokens() - bf) < 1e-5);
        CHECK(std::fabs((double) dp.expected_total_tokens() - bf) < 1e-5);
    }

    // 2. High-confidence chain vs uncertain first position
    const std::vector<std::vector<TreeCand>> sharp = {
        {{1, 0.96f}, {2, 0.02f}},
        {{3, 0.95f}, {4, 0.03f}},
        {{5, 0.94f}, {6, 0.04f}},
        {{7, 0.93f}, {8, 0.05f}},
        {{9, 0.92f}, {10, 0.06f}},
    };
    const TokenTree chain = build_optimal_tree(0, sharp, 6);
    CHECK(chain.n == 6 && chain.valid() && chain.max_depth() == 5);

    const std::vector<std::vector<TreeCand>> flat_d0 = {
        {{1, 0.25f}, {2, 0.24f}, {3, 0.23f}, {4, 0.22f}},
        {{10, 0.50f}, {11, 0.40f}},
        {{20, 0.50f}, {21, 0.40f}},
    };
    const TokenTree wide = build_optimal_tree(0, flat_d0, 8);
    CHECK(wide.n == 8 && wide.valid());
    int root_ch[TokenTree::MAX_NODES], n_rch = 0;
    wide.children_of(0, root_ch, n_rch);
    CHECK(n_rch == 4); // All 4 top-level candidates (0.25..0.22) beat any depth-2 node (max 0.25*0.5 = 0.125)

    // 3. Flat-pointer overload, deduplication, negative tokens, min_prob filter, and N = 16
    const TreeCand raw[4][3] = {
        {{10, 0.50f}, {10, 0.60f}, {-5, 0.99f}}, // duplicate 10 keeps 0.60, -5 ignored
        {{20, 0.80f}, {21, 0.15f}, {22, 0.05f}},
        {{30, 0.70f}, {31, 0.20f}, {32, 0.05f}},
        {{40, 0.60f}, {41, 0.25f}, {42, 0.05f}},
    };
    const TokenTree t16 = build_optimal_tree(99, &raw[0][0], 4, 3, 16, 0.05f);
    CHECK(t16.valid() && t16.n <= 16 && t16.n >= 6);
    CHECK(t16.find_child(0, 10) == 1 && std::fabs(t16.prob[1] - 0.60f) < 1e-6f);
    for (int i = 1; i < t16.n; ++i) CHECK(t16.prob[i] >= 0.05f - 1e-6f);
}

static void test_build_optimal_tree_seq_and_dp() {
    // Context-dependent MTP-style drafter where children depend on parent token
    int expand_calls = 0;
    auto expander = [&](const int32_t * path, int len, std::vector<TreeCand> & out) {
        ++expand_calls;
        const int32_t last = path[len - 1];
        if (len == 1) {
            out = {{10, 0.55f}, {20, 0.40f}};
        } else if (last == 10) {
            out = {{11, 0.90f}, {12, 0.08f}};
        } else if (last == 20) {
            out = {{21, 0.80f}, {22, 0.15f}};
        } else if (last == 11) {
            out = {{111, 0.85f}, {112, 0.10f}};
        } else if (last == 21) {
            out = {{211, 0.75f}};
        }
    };
    // Full tree has 1 + 2 + 4 + 3 = 10 nodes; build N = 6
    const TokenTree seq6 = build_optimal_tree_seq(0, expander, 6, 8);
    CHECK(seq6.n == 6 && seq6.valid());
    // Lazy expansion: at most N - 1 = 5 calls (root + first 4 added nodes; 5th added node completes N=6 so not expanded!)
    CHECK(expand_calls == 5);

    // Compare against building full tree then selecting N=6 via exact Tree-Knapsack DP
    const TokenTree full_seq = build_optimal_tree_seq(0, expander, 24, 8);
    const TokenTree dp6      = select_optimal_subtree(full_seq, 6);
    CHECK(std::fabs(seq6.expected_total_tokens() - dp6.expected_total_tokens()) < 1e-5f);

    // Non-monotonic node weights: Tree-Knapsack DP must still find exact global optimum
    TokenTree nm;
    nm.add_root(0);
    (void) nm.add_child(0, 1, 0.50f);
    const int b = nm.add_child(0, 2, 0.10f);
    const int c = nm.add_child(b, 3, 1.00f);
    nm.prob[c] = 0.95f; // artificial high reward behind low-prob parent b (total b+c = 1.05 > a = 0.50)
    const TokenTree pick3 = select_optimal_subtree(nm, 3);
    CHECK(pick3.n == 3 && pick3.valid());
    CHECK(pick3.find_child(0, 2) >= 0);
    CHECK(std::fabs(pick3.expected_total_tokens() - 2.05f) < 1e-5f);
}

static void test_merge_hybrid_branch() {
    // Case A: lookup diverges immediately at root on a full 8-node tree
    const std::vector<std::vector<TreeCand>> pos = {
        {{10, 0.70f}, {11, 0.20f}},
        {{20, 0.70f}, {21, 0.15f}},
        {{30, 0.70f}, {31, 0.10f}},
        {{40, 0.70f}},
    };
    TokenTree tree = build_optimal_tree(0, pos, 8);
    CHECK(tree.n == 8 && tree.valid());

    const int32_t lk1[3] = {500, 501, 502};
    const int g1 = merge_hybrid_branch(tree, lk1, 3, 8);
    CHECK(g1 == 3 && tree.n == 8 && tree.valid());
    const int n500 = tree.find_child(0, 500);
    CHECK(n500 >= 0 && tree.source[n500] == TokenTree::SRC_LOOKUP);
    const int n501 = tree.find_child(n500, 501);
    CHECK(n501 >= 0 && tree.find_child(n501, 502) >= 0);
    // Primary neural branch (10) preserved alongside lookup branch
    CHECK(tree.find_child(0, 10) >= 0);

    // Case B: shared prefix (10, 20) then diverges at (600, 601)
    TokenTree tree2 = build_optimal_tree(0, pos, 8);
    const int32_t lk2[4] = {10, 20, 600, 601};
    const int g2 = merge_hybrid_branch(tree2, lk2, 4, 8);
    CHECK(g2 == 2 && tree2.n == 8 && tree2.valid());
    const int p10 = tree2.find_child(0, 10);
    const int p20 = p10 >= 0 ? tree2.find_child(p10, 20) : -1;
    CHECK(p20 >= 0);
    const int p600 = tree2.find_child(p20, 600);
    CHECK(p600 >= 0 && tree2.find_child(p600, 601) >= 0);
    // Neural continuation 30 under shared prefix 20 preserved too!
    CHECK(tree2.find_child(p20, 30) >= 0);

    // Case C: free capacity (tree has 5 nodes, max_nodes = 12) -> zero pruning
    TokenTree tree3 = build_optimal_tree(0, pos, 5);
    const int g3 = merge_hybrid_branch(tree3, lk1, 3, 12);
    CHECK(g3 == 3 && tree3.n == 8 && tree3.valid());

    // Case D: lookup already present in tree -> 0 added
    const int32_t existing[2] = {10, 20};
    CHECK(merge_hybrid_branch(tree3, existing, 2, 12) == 0 && tree3.n == 8);

    // Case E: negative sentinel stops lookup graft cleanly
    TokenTree tree4 = build_optimal_tree(0, pos, 6);
    const int32_t lk_neg[4] = {700, 701, -1, 702};
    const int g4 = merge_hybrid_branch(tree4, lk_neg, 4, 12);
    CHECK(g4 == 2 && tree4.n == 8 && tree4.valid());

    // Case F: long lookup chain (20 tokens) on max_nodes = 8 preserves at least 1 neural child
    TokenTree tree5 = build_optimal_tree(0, pos, 8);
    int32_t long_lk[20];
    for (int i = 0; i < 20; ++i) long_lk[i] = 900 + i;
    const int g5 = merge_hybrid_branch(tree5, long_lk, 20, 8);
    CHECK(g5 == 6 && tree5.n == 8 && tree5.valid());
    CHECK(tree5.find_child(0, 10) >= 0);
    CHECK(tree5.find_child(0, 900) >= 0);
}

static void test_verify_greedy_vs_sequential_oracle() {
    // Deterministic pseudo-LLM oracle: next_logits(history) depends on full token prefix!
    constexpr int V = 32;
    auto oracle_logits = [](const std::vector<int32_t> & prefix, float * out) {
        uint64_t h = 0x123456789ABCDEF0ull;
        for (int32_t t : prefix) {
            h ^= (uint64_t) (uint32_t) t + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
        }
        for (int i = 0; i < V; ++i) {
            uint64_t z = h ^ ((uint64_t) i * 0xBF58476D1CE4E5B9ull);
            z = (z ^ (z >> 30)) * 0x94D049BB133111EBull;
            out[i] = (float) ((int32_t) (z >> 32) % 1000) * 0.01f;
        }
    };
    auto argmax = [](const float * row) -> int32_t {
        int32_t b = 0;
        for (int i = 1; i < V; ++i) if (row[i] > row[b]) b = i;
        return b;
    };

    // Generate 120 tokens sequentially (ground-truth oracle)
    std::vector<int32_t> seq_hist = {3, 7, 11, 5};
    constexpr int GEN_LEN = 120;
    std::vector<float> lbuf(V);
    for (int step = 0; step < GEN_LEN; ++step) {
        oracle_logits(seq_hist, lbuf.data());
        seq_hist.push_back(argmax(lbuf.data()));
    }

    // Generate using speculative trees (varying N in {4, 6, 8, 12, 16} + hybrid lookup merges!)
    std::mt19937 rng(42);
    std::vector<int32_t> tree_hist = {3, 7, 11, 5};
    int cycles = 0, total_accepted = 0;
    while ((int) tree_hist.size() < 4 + GEN_LEN) {
        const int max_n = (const int[]){4, 6, 8, 12, 16}[cycles % 5];
        // Build noisy drafter that sometimes agrees with oracle (50% chance at each position)
        std::vector<std::vector<TreeCand>> cands(6);
        std::vector<int32_t> tmp = tree_hist;
        for (int d = 0; d < 6; ++d) {
            oracle_logits(tmp, lbuf.data());
            const int32_t true_tok = argmax(lbuf.data());
            const int32_t r1 = (int32_t) (rng() % V);
            const int32_t r2 = (int32_t) (rng() % V);
            if (rng() % 2 == 0) {
                cands[d] = {{true_tok, 0.7f}, {r1, 0.2f}, {r2, 0.1f}};
            } else {
                cands[d] = {{r1, 0.6f}, {true_tok, 0.25f}, {r2, 0.15f}};
            }
            tmp.push_back(true_tok);
        }
        TokenTree tree = build_optimal_tree(tree_hist.back(), cands, max_n);
        if (cycles % 3 == 0) {
            int32_t lk[4] = {(int32_t) (rng() % V), (int32_t) (rng() % V), (int32_t) (rng() % V), (int32_t) (rng() % V)};
            merge_hybrid_branch(tree, lk, 4, max_n);
        }
        CHECK(tree.valid() && tree.n <= max_n);

        // Compute target logits at every tree node with stride = V + 5 (test non-tight stride)
        constexpr int STRIDE = V + 5;
        std::vector<float> tlogits((size_t) tree.n * STRIDE, -999.0f);
        std::vector<int32_t> targmax((size_t) tree.n, -1);
        for (int u = 0; u < tree.n; ++u) {
            // Build prefix for node u (tree_hist without last + path(root..u))
            std::vector<int32_t> node_hist(tree_hist.begin(), tree_hist.end() - 1);
            std::vector<int32_t> path;
            for (int cur = u; cur >= 0; cur = tree.parent[cur]) path.push_back(tree.tok[cur]);
            std::reverse(path.begin(), path.end());
            node_hist.insert(node_hist.end(), path.begin(), path.end());
            oracle_logits(node_hist, tlogits.data() + (size_t) u * STRIDE);
            targmax[u] = argmax(tlogits.data() + (size_t) u * STRIDE);
        }

        const TreeVerifyResult r_logits = verify_tree_greedy(tree, tlogits.data(), V, STRIDE);
        const TreeVerifyResult r_argmax = verify_tree_greedy(tree, targmax.data());
        CHECK(r_logits.n_accepted == r_argmax.n_accepted);
        CHECK(r_logits.n_nodes == r_logits.n_accepted + 1);
        CHECK(r_logits.bonus_token == r_argmax.bonus_token);
        CHECK(r_logits.last_node == r_logits.accepted_nodes[r_logits.n_accepted]);
        for (int k = 0; k < r_logits.n_accepted; ++k) {
            CHECK(r_logits.accepted_tokens[k] == r_argmax.accepted_tokens[k]);
            CHECK(r_logits.accepted_nodes[k + 1] == r_argmax.accepted_nodes[k + 1]);
            CHECK(tree.parent[r_logits.accepted_nodes[k + 1]] == r_logits.accepted_nodes[k]);
            CHECK(tree.tok[r_logits.accepted_nodes[k + 1]] == r_logits.accepted_tokens[k]);
        }

        const auto emitted = r_logits.emitted_tokens();
        for (int32_t tok : emitted) {
            if ((int) tree_hist.size() < 4 + GEN_LEN) tree_hist.push_back(tok);
        }
        total_accepted += r_logits.n_accepted;
        ++cycles;
    }

    CHECK(tree_hist == seq_hist);
    CHECK(total_accepted > 40);
    printf("  greedy tree vs sequential oracle: %d cycles, %d accepted draft tokens, 100%% exact match\n",
           cycles, total_accepted);
}

static void test_verify_sampled_lossless() {
    constexpr int V = 8;
    const float P0[V] = {0.32f, 0.22f, 0.14f, 0.10f, 0.08f, 0.06f, 0.05f, 0.03f};
    const float P1[V] = {0.05f, 0.10f, 0.35f, 0.25f, 0.10f, 0.07f, 0.05f, 0.03f}; // after tok 0
    const float P2[V] = {0.10f, 0.05f, 0.08f, 0.07f, 0.40f, 0.15f, 0.10f, 0.05f}; // after tok 1
    const float P3[V] = {0.15f, 0.15f, 0.15f, 0.15f, 0.10f, 0.10f, 0.10f, 0.10f}; // deeper nodes

    // --- Mode 1: Deterministic / fixed-proposal multi-branch tree (draft_probs == nullptr) ---
    {
        TokenTree tree;
        tree.add_root(0);
        const int n0 = tree.add_child(0, 0, 0.5f);  // P0[0] = 0.32
        const int n1 = tree.add_child(0, 1, 0.3f);  // P0[1] = 0.22
        const int n2 = tree.add_child(0, 5, 0.1f);  // P0[5] = 0.06 (sum children = 0.60)
        const int n02 = tree.add_child(n0, 2, 0.6f); // P1[2] = 0.35
        const int n03 = tree.add_child(n0, 3, 0.3f); // P1[3] = 0.25
        const int n14 = tree.add_child(n1, 4, 0.7f); // P2[4] = 0.40
        (void) n2; (void) n02; (void) n03; (void) n14;
        CHECK(tree.valid() && tree.n == 7);

        std::vector<float> tprobs((size_t) tree.n * V, 0.0f);
        auto set_row = [&](int u, const float * p) {
            std::copy(p, p + V, tprobs.data() + (size_t) u * V);
        };
        set_row(0, P0);
        set_row(n0, P1);
        set_row(n1, P2);
        set_row(n2, P3);
        set_row(n02, P3);
        set_row(n03, P3);
        set_row(n14, P3);

        constexpr int TRIALS = 200000;
        uint64_t rng = 0xDEADBEEFCAFEBABEull;
        long cnt0[V] = {};
        long cnt1_given_0[V] = {};
        long n_tok0_acc = 0, n_d1_acc = 0;

        for (int i = 0; i < TRIALS; ++i) {
            const TreeVerifyResult r = verify_tree_sampled(tree, tprobs.data(), V, rng);
            const auto em = r.emitted_tokens();
            CHECK(!em.empty() && em[0] >= 0 && em[0] < V);
            ++cnt0[em[0]];
            if (r.n_accepted >= 1) {
                ++n_d1_acc;
                if (em[0] == 0) {
                    ++n_tok0_acc;
                    CHECK(em.size() >= 2 && em[1] >= 0 && em[1] < V);
                    ++cnt1_given_0[em[1]];
                }
            }
        }

        // Check depth-1 marginal distribution against P0 (chi-squared + max abs error)
        double chi2_0 = 0.0, max_err_0 = 0.0;
        for (int v = 0; v < V; ++v) {
            const double exp_c = (double) TRIALS * (double) P0[v];
            const double emp_p = (double) cnt0[v] / (double) TRIALS;
            max_err_0 = std::max(max_err_0, std::fabs(emp_p - (double) P0[v]));
            chi2_0 += ((double) cnt0[v] - exp_c) * ((double) cnt0[v] - exp_c) / exp_c;
        }
        // Check depth-2 conditional distribution P(t2 | t1 = 0) against P1
        double chi2_1 = 0.0, max_err_1 = 0.0;
        for (int v = 0; v < V; ++v) {
            const double exp_c = (double) n_tok0_acc * (double) P1[v];
            const double emp_p = (double) cnt1_given_0[v] / (double) n_tok0_acc;
            max_err_1 = std::max(max_err_1, std::fabs(emp_p - (double) P1[v]));
            chi2_1 += ((double) cnt1_given_0[v] - exp_c) * ((double) cnt1_given_0[v] - exp_c) / exp_c;
        }
        // Expected depth-1 acceptance rate = P0[0] + P0[1] + P0[5] = 0.60
        const double emp_acc = (double) n_d1_acc / (double) TRIALS;
        printf("  sampled deterministic tree: max_err0=%.5f chi2_0=%.2f, max_err1=%.5f chi2_1=%.2f, acc=%.4f (exp 0.6000)\n",
               max_err_0, chi2_0, max_err_1, chi2_1, emp_acc);
        CHECK(max_err_0 < 0.004 && chi2_0 < 25.0);
        CHECK(max_err_1 < 0.006 && chi2_1 < 25.0);
        CHECK(std::fabs(emp_acc - 0.60) < 0.005);
    }

    // --- Mode 2: Stochastic SpecInfer Algorithm 1 (draft_probs != nullptr) ---
    {
        // Three mismatched draft distributions Q1, Q2, Q3 (including Q > P, Q < P, and zero support!)
        const float Q1[V] = {0.50f, 0.05f, 0.25f, 0.05f, 0.05f, 0.05f, 0.05f, 0.00f};
        const float Q2[V] = {0.10f, 0.40f, 0.10f, 0.20f, 0.05f, 0.05f, 0.05f, 0.05f};
        const float Q3[V] = {0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f};
        const float * Qs[3] = {Q1, Q2, Q3};

        auto sample_q = [](const float * q, uint64_t & st) -> int32_t {
            const double u = detail::tree_rng_uniform(st);
            double acc = 0.0;
            for (int i = 0; i < V; ++i) {
                acc += (double) q[i];
                if (u < acc) return i;
            }
            return V - 1;
        };

        constexpr int TRIALS = 200000;
        uint64_t rng = 0x13579BDF2468ACE0ull;
        long cnt[V] = {};
        long accepted = 0;

        for (int i = 0; i < TRIALS; ++i) {
            // Sample 3 independent draft children (skipping duplicate tokens by keeping distinct proposals)
            // Note: SpecInfer Algorithm 1 works for ANY sequence of independent (t_k ~ Q_k); if a duplicate token
            // happens to be sampled, TokenTree::add_child rejects duplicates so we test independent 1-child &
            // distinct-sibling multi-child cases cleanly:
            // Here we build a 3-node tree with independent draft proposals by letting each trial sample (t1 ~ Q1),
            // and when Q2/Q3 sample distinct tokens or via single-child + 2-child/3-child verification.
            // To keep Q_k's marginal exact without conditioning on distinctness, use disjoint-support Q1/Q2
            // on even trials and single-child Q1 on odd trials!
            TokenTree tree;
            tree.add_root(0);
            std::vector<float> tprobs(4 * V, 0.0f);
            std::vector<float> dprobs(4 * V, 0.0f);
            std::copy(P0, P0 + V, tprobs.data());

            if ((i & 1) == 0) {
                // Disjoint-support Q_A (tokens 0..3) and Q_B (tokens 4..7): guaranteed distinct siblings!
                const float QA[V] = {0.40f, 0.30f, 0.20f, 0.10f, 0.0f, 0.0f, 0.0f, 0.0f};
                const float QB[V] = {0.0f, 0.0f, 0.0f, 0.0f, 0.45f, 0.25f, 0.20f, 0.10f};
                const int32_t ta = sample_q(QA, rng);
                const int32_t tb = sample_q(QB, rng);
                const int ca = tree.add_child(0, ta, QA[ta]);
                const int cb = tree.add_child(0, tb, QB[tb]);
                std::copy(P3, P3 + V, tprobs.data() + ca * V);
                std::copy(P3, P3 + V, tprobs.data() + cb * V);
                std::copy(QA, QA + V, dprobs.data() + ca * V);
                std::copy(QB, QB + V, dprobs.data() + cb * V);
            } else {
                const float * q = Qs[(i >> 1) % 3];
                const int32_t t1 = sample_q(q, rng);
                const int c1 = tree.add_child(0, t1, q[t1]);
                std::copy(P3, P3 + V, tprobs.data() + c1 * V);
                std::copy(q, q + V, dprobs.data() + c1 * V);
            }

            const TreeVerifyResult r = verify_tree_sampled(tree, tprobs.data(), V, rng, V, dprobs.data());
            const auto em = r.emitted_tokens();
            CHECK(!em.empty() && em[0] >= 0 && em[0] < V);
            ++cnt[em[0]];
            if (r.n_accepted > 0) ++accepted;
        }

        double chi2 = 0.0, max_err = 0.0;
        for (int v = 0; v < V; ++v) {
            const double exp_c = (double) TRIALS * (double) P0[v];
            const double emp_p = (double) cnt[v] / (double) TRIALS;
            max_err = std::max(max_err, std::fabs(emp_p - (double) P0[v]));
            chi2 += ((double) cnt[v] - exp_c) * ((double) cnt[v] - exp_c) / exp_c;
        }
        printf("  sampled stochastic SpecInfer: max_err=%.5f chi2=%.2f, acc=%.4f\n",
               max_err, chi2, (double) accepted / (double) TRIALS);
        CHECK(max_err < 0.004 && chi2 < 25.0);
        CHECK(accepted > TRIALS / 2);
    }

    // --- Mode 3: verify_tree_sampled_logits (temp=0 matches greedy, temp=0.8 matches softmax) ---
    {
        TokenTree tree;
        tree.add_root(0);
        tree.add_child(0, 2, 0.5f);
        tree.add_child(0, 5, 0.3f);
        const float logits[3 * V] = {
            0.1f, 0.2f, 2.5f, 0.4f, 0.3f, 1.8f, 0.0f, -0.5f,
            0.1f, 3.0f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f,
            0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 4.0f, 0.7f,
        };
        uint64_t rng = 12345;
        const TreeVerifyResult rg = verify_tree_greedy(tree, logits, V);
        const TreeVerifyResult r0 = verify_tree_sampled_logits(tree, logits, V, 0.0f, rng);
        CHECK(r0.n_accepted == rg.n_accepted && r0.bonus_token == rg.bonus_token && r0.n_accepted == 1 && r0.bonus_token == 1);

        // Softmax at temperature = 0.8
        double p_exp[V], sum = 0.0;
        for (int i = 0; i < V; ++i) { p_exp[i] = std::exp((double) logits[i] / 0.8); sum += p_exp[i]; }
        for (int i = 0; i < V; ++i) p_exp[i] /= sum;
        long cnt[V] = {};
        constexpr int TRIALS = 100000;
        for (int i = 0; i < TRIALS; ++i) {
            const TreeVerifyResult rs = verify_tree_sampled_logits(tree, logits, V, 0.8f, rng);
            ++cnt[rs.emitted_tokens()[0]];
        }
        double max_err = 0.0;
        for (int i = 0; i < V; ++i) max_err = std::max(max_err, std::fabs((double) cnt[i] / TRIALS - p_exp[i]));
        CHECK(max_err < 0.005);
    }
}

int main() {
    test_tree_invariants();
    test_build_optimal_tree();
    test_build_optimal_tree_seq_and_dp();
    test_merge_hybrid_branch();
    test_verify_greedy_vs_sequential_oracle();
    test_verify_sampled_lossless();
    printf("%s: %d checks, %d failed\n", fails ? "FAIL" : "PASS", checks, fails);
    return fails ? 1 : 0;
}
