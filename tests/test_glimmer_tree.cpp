// Standalone host unit tests for Muse Glimmer 1.5 Token-Tree Speculative Verification (Wave 21 Track B):
//   1. GlTreeSpec construction, depth[], ancestor bitmask mask[], and structural invariant validation
//   2. DFlash-2 lattice top-K extraction (row_topk / extract_tree_candidates)
//   3. Greedy expected-acceptance optimal sparse tree construction (build_lattice_tree)
//   4. Hybrid DFlash-2 + Lookup branch injection & deduplication (gl_tree_merge_branch / G9_GL_HYBRID_TREE)
//   5. Greedy & seeded-PRNG sampled tree walk verification (gl_tree_verify) vs sequential decode()
//   6. In-place KV cache (global, SWA ring wrap, low-bit fp16 sink+ring) & tap compaction plans
//   7. Simulated tree RoPE + masked attention exactness vs sequential decode() along every root-to-node path
//
// Build & run on macOS or Linux (no GPU / HIP required):
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror tests/test_glimmer_tree.cpp -o /tmp/test_glimmer_tree && /tmp/test_glimmer_tree
#define G9_GL_TREE_HEADER_ONLY
#include "../src/models/muse-glimmer/dflash2.h"
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

using namespace g9;

static int g_pass = 0, g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); } \
} while (0)

// Helper: build a synthetic LatticeRow with controlled candidate IDs and per-predecessor logits.
static dfl2::LatticeRow make_row(const int32_t ids[dfl2::TOP], float base_logit = -20.0f) {
    dfl2::LatticeRow r{};
    for (int c = 0; c < dfl2::TOP; ++c) r.id[c] = ids[c];
    for (int p = 0; p < dfl2::TOP; ++p)
        for (int c = 0; c < dfl2::TOP; ++c)
            r.s[p][c] = base_logit - 0.1f * (float) c;
    return r;
}

// ------------------------------------------------------------------ 1. GlTreeSpec & bitmask invariants
static void test_tree_spec_invariants() {
    // Linear chains of size 1..16
    for (int n = 1; n <= GlTreeSpec::MAX_NODES; ++n) {
        int32_t toks[16];
        for (int i = 0; i < n; ++i) toks[i] = 100 + i;
        GlTreeSpec t = GlTreeSpec::linear(toks, n);
        CHECK(t.valid(), "linear tree valid");
        CHECK(t.is_linear(), "linear tree is_linear");
        CHECK(t.n_nodes == n, "linear tree n_nodes");
        CHECK(t.max_depth() == n - 1, "linear tree max_depth");
        for (int i = 0; i < n; ++i) {
            CHECK(t.depth[i] == i, "linear depth");
            CHECK(t.mask[i] == (uint16_t) ((1u << (i + 1)) - 1u), "linear causal bitmask");
        }
    }

    // Branching tree:
    //       0 (tok 10, d=0)
    //      / \
    //     1   3 (d=1)
    //    / \   \
    //   2   4   5 (d=2)
    //            \
    //             6 (d=3)
    GlTreeSpec t;
    t.init_root(10);
    int n1 = t.add_node(20, 0);
    int n2 = t.add_node(30, n1);
    int n3 = t.add_node(40, 0);
    int n4 = t.add_node(50, n1);
    int n5 = t.add_node(60, n3);
    int n6 = t.add_node(70, n5);
    CHECK(n1 == 1 && n2 == 2 && n3 == 3 && n4 == 4 && n5 == 5 && n6 == 6, "branching node indices");
    CHECK(t.valid(), "branching tree valid");
    CHECK(!t.is_linear(), "branching tree not linear");
    CHECK(t.max_depth() == 3, "branching max_depth == 3");

    // Verify exact ancestor bitmasks
    CHECK(t.mask[0] == 0b0000001u, "mask[0]");
    CHECK(t.mask[1] == 0b0000011u, "mask[1]");
    CHECK(t.mask[2] == 0b0000111u, "mask[2]");
    CHECK(t.mask[3] == 0b0001001u, "mask[3]: sees 0 and 3, NOT 1 or 2");
    CHECK(t.mask[4] == 0b0010011u, "mask[4]: sees 0, 1, 4, NOT 2 or 3");
    CHECK(t.mask[5] == 0b0101001u, "mask[5]: sees 0, 3, 5, NOT 1, 2, 4");
    CHECK(t.mask[6] == 0b1101001u, "mask[6]: sees 0, 3, 5, 6");

    // Duplicate sibling rejected
    CHECK(t.add_node(40, 0) == -1, "duplicate sibling under root rejected");
    CHECK(t.add_node(30, 1) == -1, "duplicate sibling under node 1 rejected");
    // Same token under a DIFFERENT parent is allowed
    int n7 = t.add_node(30, 3);
    CHECK(n7 == 7 && t.valid(), "same token under different parent allowed");

    // Re-finalize from parent[] only
    GlTreeSpec t2 = t;
    memset(t2.depth, 0, sizeof(t2.depth));
    memset(t2.mask, 0, sizeof(t2.mask));
    CHECK(!t2.valid(), "corrupted depth/mask rejected by valid()");
    CHECK(t2.finalize() && t2.valid(), "finalize recomputes depth/mask");
    CHECK(memcmp(t2.depth, t.depth, sizeof(t.depth)) == 0, "finalize depth matches");
    CHECK(memcmp(t2.mask, t.mask, sizeof(t.mask)) == 0, "finalize mask matches");

    // Invalid trees rejected
    GlTreeSpec bad = t;
    bad.parent[0] = 0;
    CHECK(!bad.valid() && !bad.finalize(), "root parent != -1 rejected");
    bad = t; bad.parent[3] = 3;
    CHECK(!bad.valid() && !bad.finalize(), "self-parent rejected");
    bad = t; bad.parent[2] = 4;
    CHECK(!bad.valid() && !bad.finalize(), "forward parent (non-topological) rejected");
    bad = t; bad.n_nodes = 0;
    CHECK(!bad.valid(), "n_nodes == 0 rejected");
    bad = t; bad.n_nodes = 17;
    CHECK(!bad.valid(), "n_nodes > 16 rejected");
    bad = t; bad.tok[3] = bad.tok[1]; // duplicate sibling under 0
    CHECK(!bad.valid(), "duplicate sibling detected by valid()");
}

// ------------------------------------------------------------------ 2. DFlash-2 Lattice top-K & Tree Builder
static void test_dflash_lattice_tree_builder() {
    // 2a. High-confidence lattice -> collapses to linear chain matching dfl2::walk
    dfl2::LatticeRow high[dfl2::P];
    for (int i = 0; i < dfl2::P; ++i) {
        int32_t ids[dfl2::TOP];
        for (int c = 0; c < dfl2::TOP; ++c) ids[c] = 1000 + i * 100 + c;
        high[i] = make_row(ids);
        // Predecessor 0 strongly prefers candidate 0 (~99.9%)
        for (int p = 0; p < dfl2::TOP; ++p) {
            high[i].s[p][0] = 10.0f;
            high[i].s[p][1] = 1.0f;
        }
    }
    int32_t lin_out[dfl2::P];
    float lin_conf[dfl2::P];
    int n_lin = dfl2::walk(high, dfl2::P, 0.0f, lin_out, lin_conf);
    CHECK(n_lin == dfl2::P, "walk returned all 15 high-conf drafts");

    dfl2::TreeCand cands[dfl2::P];
    int nc = dfl2::extract_tree_candidates(high, dfl2::P, cands, 3);
    CHECK(nc == dfl2::P, "extract_tree_candidates returned 15 rows");
    CHECK(cands[0].n == 3 && cands[0].tok[0] == 1000 && cands[0].tok[1] == 1001, "top-3 ids");
    CHECK(cands[0].prob[0] > 0.999f && cands[0].prob[1] > cands[0].prob[2], "top-3 probs sorted");

    GlTreeSpec t_lin;
    dfl2::TreeBuildOpts bo;
    bo.max_nodes = 16;
    bo.top_k = 3;
    auto res_lin = dfl2::build_lattice_tree(high, dfl2::P, 42, bo, t_lin);
    CHECK(t_lin.valid() && t_lin.is_linear() && t_lin.n_nodes == 16, "high-conf tree collapses to 16-node linear chain");
    CHECK(t_lin.tok[0] == 42, "root tok == 42");
    for (int i = 0; i < 15; ++i) CHECK(t_lin.tok[1 + i] == lin_out[i], "high-conf linear chain matches dfl2::walk");
    CHECK(res_lin.expected_acc > 14.5f, "high-conf expected acceptance > 14.5");

    // 2b. Uncertain lattice at depth 1 (55% / 35% split) with conditional depth-2 transitions
    dfl2::LatticeRow br[4];
    for (int i = 0; i < 4; ++i) {
        int32_t ids[dfl2::TOP];
        for (int c = 0; c < dfl2::TOP; ++c) ids[c] = 2000 + i * 100 + c;
        br[i] = make_row(ids, -30.0f);
    }
    // Depth 1 (row 0): cand 0 = log(0.55), cand 1 = log(0.35), cand 2 = log(0.10)
    br[0].s[0][0] = std::log(0.55f);
    br[0].s[0][1] = std::log(0.35f);
    br[0].s[0][2] = std::log(0.10f);
    // Depth 2 (row 1): conditioned on pred=0 -> cand 2 (tok 2102) has 0.90; conditioned on pred=1 -> cand 5 (tok 2105) has 0.88!
    br[1].s[0][2] = std::log(0.90f); br[1].s[0][3] = std::log(0.10f);
    br[1].s[1][5] = std::log(0.88f); br[1].s[1][6] = std::log(0.12f);
    // Depth 3 (row 2): conditioned on pred=2 -> cand 0 (0.85); conditioned on pred=5 -> cand 1 (0.80)
    br[2].s[2][0] = std::log(0.85f); br[2].s[2][1] = std::log(0.15f);
    br[2].s[5][1] = std::log(0.80f); br[2].s[5][0] = std::log(0.20f);
    // Depth 4 (row 3)
    br[3].s[0][0] = std::log(0.80f); br[3].s[1][1] = std::log(0.75f);

    GlTreeSpec t_br;
    bo.max_nodes = 8;
    bo.top_k = 3;
    auto res_br = dfl2::build_lattice_tree(br, 4, 99, bo, t_br);
    CHECK(t_br.valid() && !t_br.is_linear() && t_br.n_nodes == 8, "uncertain lattice builds 8-node branching tree");
    int c0 = t_br.find_child(0, 2000);
    int c1 = t_br.find_child(0, 2001);
    CHECK(c0 > 0 && c1 > 0, "both depth-1 top-1 (2000) and top-2 (2001) included");
    // Verify conditional children under c0 (2102) and under c1 (2105)!
    int c0_child = t_br.find_child(c0, 2102);
    int c1_child = t_br.find_child(c1, 2105);
    CHECK(c0_child > 0, "conditional depth-2 child 2102 under pred 0");
    CHECK(c1_child > 0, "conditional depth-2 child 2105 under pred 1");
    // Verify tree expected acceptance beats linear chain of depth 4 (0.55 + 0.495 + 0.42075 + 0.3366 = 1.802)
    float lin_exp = 0.55f + 0.55f * 0.90f + 0.55f * 0.90f * 0.85f + 0.55f * 0.90f * 0.85f * 0.80f;
    CHECK(res_br.expected_acc > lin_exp + 0.5f, "branching tree expected_acc strictly exceeds linear chain");
}

// ------------------------------------------------------------------ 3. Hybrid Lookup Branch Injection
static void test_hybrid_lookup_tree() {
    dfl2::LatticeRow lat[8];
    for (int i = 0; i < 8; ++i) {
        int32_t ids[dfl2::TOP];
        for (int c = 0; c < dfl2::TOP; ++c) ids[c] = 3000 + i * 100 + c;
        lat[i] = make_row(ids, -20.0f);
        for (int p = 0; p < dfl2::TOP; ++p) {
            lat[i].s[p][0] = std::log(0.70f);
            lat[i].s[p][1] = std::log(0.25f);
            lat[i].s[p][2] = std::log(0.05f);
        }
    }

    // 3a. Lookup disagrees at root -> injects Branch B under root 0
    int32_t lk_disagree[6] = {9001, 9002, 9003, 9004, 9005, 9006};
    GlTreeSpec th;
    dfl2::TreeBuildOpts bo;
    bo.max_nodes = 12;
    bo.top_k = 3;
    bo.lk_toks = lk_disagree;
    bo.lk_n = 6;
    bo.lk_max_nodes = 4;
    auto rh = dfl2::build_lattice_tree(lat, 8, 77, bo, th);
    CHECK(th.valid() && !th.is_linear() && th.n_nodes == 12, "hybrid disagree builds 12-node valid tree");
    CHECK(rh.lk_added == 4, "hybrid added 4 lookup nodes");
    int b_root = th.find_child(0, 9001);
    int a_root = th.find_child(0, 3000);
    CHECK(a_root > 0 && b_root > 0, "both DFlash Branch A (3000) and Lookup Branch B (9001) present under root");
    int b2 = th.find_child(b_root, 9002);
    int b3 = th.find_child(b2, 9003);
    int b4 = th.find_child(b3, 9004);
    CHECK(b2 > 0 && b3 > 0 && b4 > 0, "lookup chain 9001->9002->9003->9004 linked properly");
    CHECK(th.depth[b4] == 4, "lookup branch depth == 4");
    // Branch B must NOT attend to Branch A
    CHECK(((th.mask[b4] >> a_root) & 1u) == 0, "Branch B masked from Branch A");
    CHECK(((th.mask[b4] >> b_root) & 1u) == 1, "Branch B attends to its own ancestor b_root");

    // 3b. Lookup shares 2-token prefix with DFlash-2 then diverges at depth 3 -> zero duplicates, forks at depth 3
    int32_t lk_prefix[5] = {3000, 3100, 9500, 9501, 9502};
    GlTreeSpec tp;
    bo.lk_toks = lk_prefix;
    bo.lk_n = 5;
    bo.lk_max_nodes = 4;
    auto rp = dfl2::build_lattice_tree(lat, 8, 77, bo, tp);
    CHECK(tp.valid() && tp.n_nodes == 12, "hybrid prefix-sharing fills all 12 slots");
    CHECK(rp.lk_added == 3, "only the 3 diverging lookup tokens added (2 shared)");
    int p1 = tp.find_child(0, 3000);
    int p2 = tp.find_child(p1, 3100);
    int p3_dfl = tp.find_child(p2, 3200);
    int p3_lk  = tp.find_child(p2, 9500);
    CHECK(p1 > 0 && p2 > 0 && p3_dfl > 0 && p3_lk > 0, "forks cleanly at depth 3 after shared prefix");
    CHECK(tp.depth[p3_lk] == 3 && ((tp.mask[p3_lk] >> p3_dfl) & 1u) == 0, "fork siblings isolated");

    // 3c. Negative token in lookup branch stops cleanly (image placeholder safety)
    int32_t lk_neg[4] = {9100, -1, 9102, 9103};
    GlTreeSpec tn;
    bo.lk_toks = lk_neg;
    bo.lk_n = 4;
    auto rn = dfl2::build_lattice_tree(lat, 8, 77, bo, tn);
    CHECK(tn.valid() && rn.lk_added == 1, "negative token truncates lookup branch safely");
    for (int i = 0; i < tn.n_nodes; ++i) CHECK(tn.tok[i] >= 0, "no negative tokens in tree");
}

// ------------------------------------------------------------------ 4. Greedy & Seeded Sampled Tree Walk Equivalence
static void test_tree_walk_equivalence() {
    // Deterministic hash-based oracle "target model" + stateful PRNG sampler.
    // Given full token history H[0..len-1], oracle returns a deterministic top-4 distribution.
    auto oracle_draw = [](const std::vector<int32_t> & hist, uint64_t & rng_state, bool greedy) -> int32_t {
        uint64_t h = 1469598103934665603ull;
        for (int32_t t : hist) { h ^= (uint64_t) (uint32_t) t; h *= 1099511628211ull; }
        int32_t cands[4] = {
            (int32_t) ((h >> 0) % 8),
            (int32_t) ((h >> 8) % 8),
            (int32_t) ((h >> 16) % 8),
            (int32_t) ((h >> 24) % 8)
        };
        if (greedy) return cands[0];
        rng_state = rng_state * 6364136223846793005ull + 1442695040888963407ull;
        int pick = (int) ((rng_state >> 60) & 3u);
        return cands[pick];
    };

    for (int mode = 0; mode < 2; ++mode) {
        const bool greedy = (mode == 0);
        const int32_t STOP_TOK = 99;
        uint64_t ref_rng = 0x123456789abcdef0ull, tree_rng = ref_rng;
        std::vector<int32_t> ref_hist = {1, 2, 3, 4};
        std::vector<int32_t> tree_hist = ref_hist;

        // Generate 80 tokens sequentially (reference)
        std::vector<int32_t> ref_gen;
        int32_t ref_pend = oracle_draw(ref_hist, ref_rng, greedy);
        for (int step = 0; step < 80; ++step) {
            if (ref_pend == STOP_TOK) break;
            ref_gen.push_back(ref_pend);
            ref_hist.push_back(ref_pend);
            ref_pend = oracle_draw(ref_hist, ref_rng, greedy);
        }

        // Generate with random branching trees and verify 100% bit-exact match + exact RNG state match!
        std::vector<int32_t> tree_gen;
        int32_t pend = oracle_draw(tree_hist, tree_rng, greedy);
        uint64_t tgen = 0xdeadbeefcafe1234ull;
        auto next_u = [&] { tgen = tgen * 6364136223846793005ull + 1u; return tgen >> 32; };
        int off_spine_hits = 0;

        while ((int) tree_gen.size() < 80 && pend != STOP_TOK) {
            // Build a random valid branching tree of 10..16 nodes rooted at pend
            GlTreeSpec tree;
            tree.init_root(pend);
            const int target_n = 10 + (int) (next_u() % 7);
            for (int tries = 0; tries < 128 && tree.n_nodes < target_n; ++tries) {
                int p = (int) (next_u() % (uint64_t) tree.n_nodes);
                int32_t tk = (int32_t) (next_u() % 8);
                tree.add_node(tk, p);
            }
            CHECK(tree.valid(), "random test tree valid");

            // Simulate verify_tree: node u's history is tree_hist + ancestor tokens along mask[u]
            auto draw_node = [&](int u) -> int32_t {
                std::vector<int32_t> h = tree_hist;
                for (int j = 0; j <= u; ++j)
                    if ((tree.mask[u] >> j) & 1u) h.push_back(tree.tok[j]);
                return oracle_draw(h, tree_rng, greedy);
            };
            int acc_nodes[16];
            int32_t acc_toks[16];
            int32_t next_tok = -1;
            int a = gl_tree_verify(tree, draw_node, [&](int32_t y) { return y == STOP_TOK || (int) tree_gen.size() + 1 >= 80; },
                                   acc_nodes, acc_toks, next_tok);
            CHECK(gl_tree_path_valid(tree, acc_nodes, 1 + a), "accepted tree path valid");
            for (int j = 1; j <= a; ++j) if (acc_nodes[j] != j) { ++off_spine_hits; break; }

            // Commit accepted tokens [0..a]
            for (int j = 0; j <= a; ++j) {
                if ((int) tree_gen.size() < 80) {
                    tree_gen.push_back(acc_toks[j]);
                    tree_hist.push_back(acc_toks[j]);
                }
            }
            pend = next_tok;
            if (pend == STOP_TOK) break;
        }
        CHECK(tree_gen == ref_gen, greedy ? "greedy tree walk matches sequential decode 100%" : "seeded sampled tree walk matches sequential decode 100%");
        if (tree_gen.size() == ref_gen.size() && pend == ref_pend) {
            CHECK(tree_rng == ref_rng, "RNG state bit-identical after tree walk");
        }
        CHECK(off_spine_hits > 0, "random branching trees exercised off-spine acceptance");
    }

    // Explicit stop-token test: even if a stop token appears as a child in the tree, ends() stops BEFORE accepting it into KV!
    {
        GlTreeSpec tr;
        tr.init_root(5);
        int n1 = tr.add_node(7, 0);
        int n2 = tr.add_node(99, n1); // STOP_TOK inside tree!
        int n3 = tr.add_node(8, n2);
        CHECK(n1 == 1 && n2 == 2 && n3 == 3 && tr.valid(), "stop-token tree valid");
        int draw_calls = 0;
        auto draw = [&](int u) -> int32_t {
            ++draw_calls;
            if (u == 0) return 7;
            if (u == 1) return 99; // hits STOP_TOK!
            return 8;
        };
        int acc_nodes[16];
        int32_t acc_toks[16];
        int32_t next_tok = -1;
        int a = gl_tree_verify(tr, draw, [](int32_t y) { return y == 99; }, acc_nodes, acc_toks, next_tok);
        CHECK(a == 1 && next_tok == 99 && draw_calls == 2, "stop token returned as next without advancing into KV or drawing child");
        CHECK(acc_nodes[0] == 0 && acc_nodes[1] == 1 && acc_toks[0] == 5 && acc_toks[1] == 7, "only pre-stop path accepted");
    }
}

// ------------------------------------------------------------------ 5. KV & Tap Compaction Plans (In-Place Execution)
static void test_kv_compaction_plans() {
    GlTreeSpec t;
    t.init_root(100);
    t.add_node(101, 0); // 1 (d=1)
    t.add_node(102, 1); // 2 (d=2)
    t.add_node(103, 0); // 3 (d=1)
    t.add_node(104, 3); // 4 (d=2)
    t.add_node(105, 4); // 5 (d=3)
    t.add_node(106, 1); // 6 (d=2)
    t.add_node(107, 5); // 7 (d=4)
    CHECK(t.valid(), "compaction test tree valid");

    // Spine path: [0, 1, 2] -> 0 moves!
    int spine[3] = {0, 1, 2};
    CHECK(gl_tree_path_valid(t, spine, 3), "spine path valid");
    CHECK(gl_compact_plan_global(spine, 3, 50).n_moves == 0, "spine global compaction requires 0 moves");
    CHECK(gl_compact_plan_swa(spine, 3, 50, 2303).n_moves == 0, "spine SWA compaction requires 0 moves");
    CHECK(gl_compact_plan_lbwin(spine, 3, 50, 8, 96).n_moves == 0, "spine lbwin compaction requires 0 moves");
    CHECK(gl_compact_plan_taps(spine, 3).n_moves == 0, "spine tap compaction requires 0 moves");

    // Invalid paths rejected
    int bad_root[2] = {1, 2};
    int bad_jump[3] = {0, 1, 4};
    int bad_dup[3]  = {0, 1, 1};
    CHECK(!gl_tree_path_valid(t, bad_root, 2), "non-zero root rejected");
    CHECK(!gl_tree_path_valid(t, bad_jump, 3), "non-parent jump rejected");
    CHECK(!gl_tree_path_valid(t, bad_dup, 3), "duplicate node rejected");

    // Branch path: [0, 3, 4, 5, 7] (n_acc = 5)
    int path[5] = {0, 3, 4, 5, 7};
    CHECK(gl_tree_path_valid(t, path, 5), "branch path valid");

    auto exec_plan = [](std::vector<int> & buf, const GlCompactPlan & p) {
        for (int m = 0; m < p.n_moves; ++m) buf[(size_t) p.dst[m]] = buf[(size_t) p.src[m]];
    };

    // 5a. Global KV compaction across several pos0 values
    for (int pos0 : {0, 1, 7, 100, 4090}) {
        std::vector<int> kv((size_t) pos0 + 16, -1);
        for (int i = 0; i < pos0; ++i) kv[(size_t) i] = 10000 + i;
        for (int u = 0; u < t.n_nodes; ++u) kv[(size_t) (pos0 + u)] = 20000 + u;
        auto pg = gl_compact_plan_global(path, 5, pos0);
        CHECK(pg.n_moves == 4, "global compaction has 4 moves for [0,3,4,5,7]");
        exec_plan(kv, pg);
        for (int i = 0; i < pos0; ++i) CHECK(kv[(size_t) i] == 10000 + i, "global prefix untouched");
        for (int d = 0; d < 5; ++d) CHECK(kv[(size_t) (pos0 + d)] == 20000 + path[d], "global compacted row exact");
    }

    // 5b. SWA ring compaction across wrap boundary (W = 64 and W = 2303)
    for (int W : {64, 2303}) {
        for (int off : {-10, -5, -1, 0, 1, 5}) {
            const int pos0 = W + off;
            std::vector<int> ring((size_t) W, -1);
            // Fill valid prefix window [pos0 - 40, pos0)
            for (int p = pos0 - 40; p < pos0; ++p) ring[(size_t) (p % W)] = 30000 + p;
            // Write tree nodes at (pos0 + u) % W
            for (int u = 0; u < t.n_nodes; ++u) ring[(size_t) ((pos0 + u) % W)] = 40000 + u;
            auto ps = gl_compact_plan_swa(path, 5, pos0, W);
            exec_plan(ring, ps);
            // Prefix window [pos0 - 40, pos0) untouched
            for (int p = pos0 - 40; p < pos0; ++p) CHECK(ring[(size_t) (p % W)] == 30000 + p, "SWA prefix untouched across wrap");
            // Accepted nodes compacted into (pos0 + d) % W
            for (int d = 0; d < 5; ++d) CHECK(ring[(size_t) ((pos0 + d) % W)] == 40000 + path[d], "SWA compacted row exact across wrap");
        }
    }

    // 5c. Low-bit FP16 window (LB_SINK = 8, LB_RING = 96) across sink boundary & ring wrap
    const int SINK = 8, RING = 96;
    auto wrow = [&](int p) { return p < SINK ? p : SINK + p % RING; };
    for (int pos0 : {0, 3, 6, 7, 8, 90, 95, 96, 100, 5000}) {
        std::vector<int> win((size_t) (SINK + RING), -1);
        const int p_lo = std::max(0, pos0 - 64);
        for (int p = 0; p < std::min(pos0, SINK); ++p) win[(size_t) wrow(p)] = 50000 + p;
        for (int p = std::max(SINK, p_lo); p < pos0; ++p) win[(size_t) wrow(p)] = 50000 + p;
        for (int u = 0; u < t.n_nodes; ++u) win[(size_t) wrow(pos0 + u)] = 60000 + u;
        auto pl = gl_compact_plan_lbwin(path, 5, pos0, SINK, RING);
        exec_plan(win, pl);
        for (int p = 0; p < std::min(pos0, SINK); ++p) CHECK(win[(size_t) wrow(p)] == 50000 + p, "lbwin sinks untouched");
        for (int p = std::max(SINK, p_lo); p < pos0; ++p) CHECK(win[(size_t) wrow(p)] == 50000 + p, "lbwin recent prefix untouched");
        for (int d = 0; d < 5; ++d) CHECK(win[(size_t) wrow(pos0 + d)] == 60000 + path[d], "lbwin compacted row exact");
    }

    // 5d. Tap compaction
    std::vector<int> taps(16, -1);
    for (int u = 0; u < t.n_nodes; ++u) taps[(size_t) u] = 70000 + u;
    exec_plan(taps, gl_compact_plan_taps(path, 5));
    for (int d = 0; d < 5; ++d) CHECK(taps[(size_t) d] == 70000 + path[d], "tap row compacted exact");
}

// ------------------------------------------------------------------ 6. Simulated RoPE + Tree-Masked Attention Exactness
static void test_simulated_rope_tree_attention() {
    constexpr int D = 8;
    constexpr int PREFIX = 12;
    constexpr int SWA = 8;
    float inv_freq[D / 2];
    for (int i = 0; i < D / 2; ++i) inv_freq[i] = std::pow(10000.0f, -2.0f * (float) i / (float) D);

    auto apply_rope = [&](const float in[D], int pos, float out[D]) {
        for (int i = 0; i < D / 2; ++i) {
            float th = (float) pos * inv_freq[i];
            float c = std::cos(th), s = std::sin(th);
            out[2 * i]     = in[2 * i] * c - in[2 * i + 1] * s;
            out[2 * i + 1] = in[2 * i] * s + in[2 * i + 1] * c;
        }
    };
    auto tok_vec = [](int32_t tok, int kind, float out[D]) {
        uint32_t s = (uint32_t) (tok * 2654435761u + kind * 97u + 13u);
        for (int d = 0; d < D; ++d) {
            s = s * 1664525u + 1013904223u;
            out[d] = ((float) (s >> 16) / 65536.0f - 0.5f) * 2.0f;
        }
    };

    // Prefix KV (RoPE'd at positions 0..PREFIX-1)
    float K_pref[PREFIX][D], V_pref[PREFIX][D];
    for (int p = 0; p < PREFIX; ++p) {
        float kr[D];
        tok_vec(10 + p, 1, kr);
        apply_rope(kr, p, K_pref[p]);
        tok_vec(10 + p, 2, V_pref[p]);
    }

    // Branching tree at pos0 = PREFIX
    GlTreeSpec tr;
    tr.init_root(50);
    int n1 = tr.add_node(51, 0);
    int n2 = tr.add_node(52, n1);
    int n3 = tr.add_node(53, 0);
    int n4 = tr.add_node(54, n3);
    int n5 = tr.add_node(55, n4);
    CHECK(n1 == 1 && n2 == 2 && n3 == 3 && n4 == 4 && n5 == 5 && tr.valid(), "attn tree valid");

    // Tree pass Q, K (RoPE at pos0 + depth[u]), V stored at slots pos0 + u
    float Q_tr[6][D], K_tr[6][D], V_tr[6][D];
    for (int u = 0; u < tr.n_nodes; ++u) {
        float qr[D], kr[D];
        tok_vec(tr.tok[u], 0, qr); apply_rope(qr, PREFIX + tr.depth[u], Q_tr[u]);
        tok_vec(tr.tok[u], 1, kr); apply_rope(kr, PREFIX + tr.depth[u], K_tr[u]);
        tok_vec(tr.tok[u], 2, V_tr[u]);
    }

    // Compare tree-masked SWA attention output for EVERY node u against sequential decode along u's ancestor chain!
    const float scale = 1.0f / std::sqrt((float) D);
    for (int u = 0; u < tr.n_nodes; ++u) {
        const int p_eff = PREFIX + tr.depth[u];
        const int lo = std::max(0, p_eff - SWA + 1);

        // Tree-masked attention
        float scores[PREFIX + 6];
        float mx = -INFINITY;
        for (int k = 0; k < PREFIX + tr.n_nodes; ++k) {
            bool vis = k >= lo && (k < PREFIX || (((tr.mask[u] >> (k - PREFIX)) & 1u) != 0));
            if (!vis) { scores[k] = -INFINITY; continue; }
            const float * Kk = k < PREFIX ? K_pref[k] : K_tr[k - PREFIX];
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) dot += Q_tr[u][d] * Kk[d];
            scores[k] = dot * scale;
            mx = std::max(mx, scores[k]);
        }
        float out_tree[D] = {}, sum = 0.0f;
        for (int k = 0; k < PREFIX + tr.n_nodes; ++k) {
            if (scores[k] == -INFINITY) continue;
            float w = std::exp(scores[k] - mx);
            sum += w;
            const float * Vk = k < PREFIX ? V_pref[k] : V_tr[k - PREFIX];
            for (int d = 0; d < D; ++d) out_tree[d] += w * Vk[d];
        }
        for (int d = 0; d < D; ++d) out_tree[d] /= sum;

        // Sequential decode reference along ancestor chain of u
        std::vector<int> anc;
        for (int j = 0; j <= u; ++j) if ((tr.mask[u] >> j) & 1u) anc.push_back(j);
        CHECK((int) anc.size() == tr.depth[u] + 1, "ancestor chain length == depth + 1");
        float mx_ref = -INFINITY;
        std::vector<float> s_ref((size_t) (p_eff + 1), -INFINITY);
        for (int p = lo; p <= p_eff; ++p) {
            float Kk[D];
            if (p < PREFIX) memcpy(Kk, K_pref[p], sizeof(Kk));
            else {
                float kr[D];
                tok_vec(tr.tok[anc[(size_t) (p - PREFIX)]], 1, kr);
                apply_rope(kr, p, Kk);
            }
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) dot += Q_tr[u][d] * Kk[d];
            s_ref[(size_t) p] = dot * scale;
            mx_ref = std::max(mx_ref, s_ref[(size_t) p]);
        }
        float out_ref[D] = {}, sum_ref = 0.0f;
        for (int p = lo; p <= p_eff; ++p) {
            float w = std::exp(s_ref[(size_t) p] - mx_ref);
            sum_ref += w;
            float Vk[D];
            if (p < PREFIX) memcpy(Vk, V_pref[p], sizeof(Vk));
            else tok_vec(tr.tok[anc[(size_t) (p - PREFIX)]], 2, Vk);
            for (int d = 0; d < D; ++d) out_ref[d] += w * Vk[d];
        }
        for (int d = 0; d < D; ++d) out_ref[d] /= sum_ref;

        float max_diff = 0.0f;
        for (int d = 0; d < D; ++d) max_diff = std::max(max_diff, std::fabs(out_tree[d] - out_ref[d]));
        CHECK(max_diff == 0.0f, "tree-masked SWA+RoPE attention bit-identical to sequential decode along ancestor path");
    }
}

int main() {
    test_tree_spec_invariants();
    test_dflash_lattice_tree_builder();
    test_hybrid_lookup_tree();
    test_tree_walk_equivalence();
    test_kv_compaction_plans();
    test_simulated_rope_tree_attention();
    printf("test_glimmer_tree: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
