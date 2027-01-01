#pragma once
// Reusable header-only C++17 Hybrid Multi-Source Token-Tree Controller for Qwen4-35B-A3B (Wave 26 Track C).
// Designed to be included cleanly by both tools/g9-gen.cpp and tools/g9-server.cpp (zero HIP dependency;
// depends only on qwen35.h / tree_spec.h).
//
// Builds optimal <= 16-node DFS-preorder Q4TreeSpec trees respecting <= 3 fork points (and <= 3 peak LIFO
// fork-stack depth for k_gdn_tree) from:
//   - DFlash-2 top-K lattice (dfl_draft_tree) + optional Lookup / NgramStack / RepoIndex Branch B (G9_Q4_HYBRID_TREE=1)
//   - MTP linear chain + top-2 alternative forks + optional Lookup / NgramStack / RepoIndex Branch B (G9_Q4_HYBRID_TREE=1)
// Provides lossless greedy and sampled verification wrappers delegating directly to src/core/tree_spec.h.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "../qwen3.8-27b/qwen35.h"

namespace g9 {

struct Q4TreeCfg {
    static constexpr int MAX_FORK_POINTS = 3;

    bool enabled = false;             // G9_Q4_TREE=0|1 (default 0)
    bool hybrid = true;               // G9_Q4_HYBRID_TREE=0|1 (default 1 when tree enabled)
    int width = 0;                    // G9_Q4_TREE_W (0 = adaptive, else clamped to [2, 16])
    int branch_k = 3;                 // G9_Q4_TREE_K (default 3, clamped to [1, 4])
    int min_width = 6;                // adaptive floor
    int max_width = 12;               // adaptive ceiling without lookup branch
    int hybrid_max_width = 16;        // adaptive ceiling when lookup branch is grafted
    int max_forks = MAX_FORK_POINTS;  // max distinct fork points (clamped to [0, 3])
    float min_prob = 0.02f;           // G9_Q4_TREE_MIN_P (min cumulative prob for neural expansion)
    float lookup_step_prob = 0.85f;   // prior step probability for Lookup / NgramStack Branch B
    int mtp_alt_forks = 2;            // max top-2 alternative forks along MTP chain ([0, 3])
    float mtp_alt_min_prob = 0.12f;   // min conditional prob of top-2 MTP candidate to fork
    bool adaptive = true;             // use EMA acceptance to size tree when width == 0

    static Q4TreeCfg parse(const char * e_tree,
                           const char * e_w,
                           const char * e_k,
                           const char * e_hybrid = nullptr,
                           const char * e_min_p = nullptr) {
        Q4TreeCfg c;
        const Q4TreeEnv base = Q4TreeEnv::parse(e_tree, e_w, e_k);
        c.enabled = base.enabled;
        c.width = base.width;
        c.branch_k = base.branch_k;
        if (e_hybrid && *e_hybrid) c.hybrid = std::atoi(e_hybrid) != 0;
        if (e_min_p && *e_min_p) {
            const float mp = (float) std::atof(e_min_p);
            if (std::isfinite(mp)) c.min_prob = std::max(0.0f, std::min(0.95f, mp));
        }
        c.clamp();
        return c;
    }

    static Q4TreeCfg from_env() {
        return parse(std::getenv("G9_Q4_TREE"),
                     std::getenv("G9_Q4_TREE_W"),
                     std::getenv("G9_Q4_TREE_K"),
                     std::getenv("G9_Q4_HYBRID_TREE"),
                     std::getenv("G9_Q4_TREE_MIN_P"));
    }

    void clamp() {
        if (width < 0) width = 0;
        if (width > 0) width = std::max(2, std::min(Q4TreeSpec::MAX_NODES, width));
        branch_k = std::max(1, std::min(4, branch_k));
        min_width = std::max(2, std::min(Q4TreeSpec::MAX_NODES, min_width));
        max_width = std::max(min_width, std::min(Q4TreeSpec::MAX_NODES, max_width));
        hybrid_max_width = std::max(max_width, std::min(Q4TreeSpec::MAX_NODES, hybrid_max_width));
        max_forks = std::max(0, std::min(MAX_FORK_POINTS, max_forks));
        mtp_alt_forks = std::max(0, std::min(MAX_FORK_POINTS, mtp_alt_forks));
        min_prob = std::isfinite(min_prob) ? std::max(0.0f, std::min(0.95f, min_prob)) : 0.02f;
        lookup_step_prob = std::isfinite(lookup_step_prob) ? std::max(0.05f, std::min(1.0f, lookup_step_prob)) : 0.85f;
        mtp_alt_min_prob = std::isfinite(mtp_alt_min_prob) ? std::max(0.0f, std::min(0.95f, mtp_alt_min_prob)) : 0.12f;
    }

    int effective_width(float ema_accept, bool has_lookup_branch) const {
        if (width > 0) return std::max(2, std::min(Q4TreeSpec::MAX_NODES, width));
        const int hi = has_lookup_branch ? hybrid_max_width : max_width;
        if (!adaptive) return hi;
        const float a = std::isfinite(ema_accept) ? std::max(0.0f, std::min(1.0f, ema_accept)) : 0.5f;
        // Bucket to {min_width, 8, 12, 16} so HIP graph capture stays at <= 3 keys!
        const int target = min_width + (int) std::lround((double) a * (double) (hi - min_width));
        if (target <= 8) return std::max(min_width, std::min(hi, 8));
        if (target <= 12) return std::max(min_width, std::min(hi, 12));
        return std::max(min_width, std::min(hi, 16));
    }
};

// One MTP draft step: primary top-1 token + optional top-2 alternative candidate.
struct Q4MtpStepCand {
    int32_t tok0 = -1;
    float   prob0 = 0.85f;
    int32_t tok1 = -1;
    float   prob1 = 0.0f;

    // Convert top-2 logits (v0 >= v1) into calibrated conditional probabilities.
    static Q4MtpStepCand from_top2_logits(int32_t id0, float v0, int32_t id1, float v1, float temp = 1.0f) {
        Q4MtpStepCand c;
        c.tok0 = id0;
        c.tok1 = (id1 >= 0 && id1 != id0) ? id1 : -1;
        const float t = (std::isfinite(temp) && temp > 1e-4f) ? temp : 1.0f;
        const double gap = (std::isfinite(v0) && std::isfinite(v1)) ? std::max(0.0, ((double) v0 - (double) v1) / (double) t) : 4.0;
        const double e1 = std::exp(-std::min(gap, 20.0));
        // Reserve a small tail mass (~5%) for tokens outside top-2 so cumulative probabilities remain realistic.
        const double z = 1.0 + e1 + 0.05;
        c.prob0 = (float) (1.0 / z);
        c.prob1 = c.tok1 >= 0 ? (float) (e1 / z) : 0.0f;
        return c;
    }
};

// Built DFS-preorder token tree paired with a node-aligned TokenTree and per-node provenance tags.
struct Q4TreeBuildResult {
    Q4TreeSpec spec{};                                      // validated DFS-preorder tree (n <= 16, n_forks <= 3)
    TokenTree  tt{};                                        // matching TokenTree in spec's exact node order 0..spec.n-1
    bool       is_primary[Q4TreeSpec::MAX_NODES] = {};      // true iff node lies on primary top-1 chain
    uint8_t    source[Q4TreeSpec::MAX_NODES] = {};          // TokenTree::SRC_ROOT / SRC_NEURAL / SRC_LOOKUP
    int        lookup_grafted = 0;                          // number of newly grafted SRC_LOOKUP nodes
    int        fork_points = 0;                             // number of distinct nodes with > 1 children (<= 3)

    bool valid() const { return spec.valid() && tt.valid() && spec.n == tt.n && spec.n_forks <= 3 && fork_points <= 3; }
    bool has_lookup() const { return lookup_grafted > 0; }
};

// Result of lossless greedy or sampled tree verification with branch-recovery telemetry.
struct Q4TreeVerifyOut {
    TreeVerifyResult res{};
    bool alt_recovered = false;       // true iff accepted path diverged from primary top-1 chain
    bool lookup_recovered = false;    // true iff >= 1 accepted draft node came from SRC_LOOKUP
};

// Cumulative telemetry for Qwen4 hybrid token-tree decoding (used by g9-gen --tree-bench and g9-server).
struct Q4TreeStats {
    int64_t cycles = 0;
    int64_t total_nodes = 0;
    int64_t total_accepted = 0;
    int64_t total_emitted = 0;
    int64_t alt_recoveries = 0;
    int64_t lookup_recoveries = 0;
    int64_t hybrid_cycles = 0;
    int64_t lookup_nodes_grafted = 0;
    int64_t max_forks_seen = 0;
    int64_t max_fork_points_seen = 0;
    int64_t graph_replays = 0;
    double  draft_ms = 0.0;
    double  verify_ms = 0.0;
    double  commit_ms = 0.0;
    float   ema_accept = 0.5f;
    int64_t depth_hist[Q4TreeSpec::MAX_NODES + 1] = {};

    void reset() { *this = Q4TreeStats{}; }

    double mean_nodes() const { return cycles > 0 ? (double) total_nodes / (double) cycles : 0.0; }
    double mean_accepted() const { return cycles > 0 ? (double) total_accepted / (double) cycles : 0.0; }
    double tok_per_pass() const { return cycles > 0 ? (double) total_emitted / (double) cycles : 0.0; }

    void record_cycle(const Q4TreeBuildResult & built,
                      const Q4TreeVerifyOut & ver,
                      double d_ms = 0.0,
                      double v_ms = 0.0,
                      double c_ms = 0.0) {
        ++cycles;
        total_nodes += built.spec.n;
        total_accepted += ver.res.n_accepted;
        total_emitted += ver.res.n_accepted + (ver.res.bonus_token >= 0 ? 1 : 0);
        if (ver.alt_recovered) ++alt_recoveries;
        if (ver.lookup_recovered) ++lookup_recoveries;
        if (built.lookup_grafted > 0) {
            ++hybrid_cycles;
            lookup_nodes_grafted += built.lookup_grafted;
        }
        if (built.spec.n_forks > max_forks_seen) max_forks_seen = built.spec.n_forks;
        if (built.fork_points > max_fork_points_seen) max_fork_points_seen = built.fork_points;
        draft_ms += d_ms;
        verify_ms += v_ms;
        commit_ms += c_ms;
        const int d_clamped = std::max(0, std::min(Q4TreeSpec::MAX_NODES, ver.res.n_accepted));
        ++depth_hist[d_clamped];
        const int md = std::max(1, built.spec.max_depth());
        const float ratio = std::max(0.0f, std::min(1.0f, (float) ver.res.n_accepted / (float) md));
        ema_accept += (ratio - ema_accept) * 0.25f;
    }
};

class Q4HybridTreeBuilder {
public:
    Q4TreeCfg cfg;
    Q4TreeStats stats;

    Q4HybridTreeBuilder() = default;
    explicit Q4HybridTreeBuilder(const Q4TreeCfg & c) : cfg(c) { cfg.clamp(); }

    static int count_fork_points(const Q4TreeSpec & spec) {
        if (spec.n <= 1) return 0;
        int cc[Q4TreeSpec::MAX_NODES] = {};
        for (int i = 1; i < spec.n; ++i) {
            if (spec.parent[i] >= 0 && spec.parent[i] < spec.n) ++cc[spec.parent[i]];
        }
        int fp = 0;
        for (int i = 0; i < spec.n; ++i) if (cc[i] > 1) ++fp;
        return fp;
    }

    static int count_fork_points_tt(const TokenTree & tt) {
        if (tt.n <= 1) return 0;
        int cc[TokenTree::MAX_NODES] = {};
        for (int i = 1; i < tt.n; ++i) {
            if (tt.parent[i] >= 0 && tt.parent[i] < tt.n) ++cc[tt.parent[i]];
        }
        int fp = 0;
        for (int i = 0; i < tt.n; ++i) if (cc[i] > 1) ++fp;
        return fp;
    }

    // Prune secondary branches from the lowest-value fork points until distinct fork points <= max_fp.
    static void enforce_max_forks(TokenTree & tt, int max_fp) {
        max_fp = std::max(0, std::min(Q4TreeCfg::MAX_FORK_POINTS, max_fp));
        while (tt.n > 1) {
            int cc[TokenTree::MAX_NODES] = {};
            for (int i = 1; i < tt.n; ++i) ++cc[tt.parent[i]];
            int n_fp = 0;
            for (int i = 0; i < tt.n; ++i) if (cc[i] > 1) ++n_fp;
            if (n_fp <= max_fp) break;

            // Compute expected-value subtree mass and lookup presence for every node (bottom-up).
            double sub_mass[TokenTree::MAX_NODES] = {};
            bool sub_lookup[TokenTree::MAX_NODES] = {};
            for (int i = tt.n - 1; i >= 0; --i) {
                sub_mass[i] += (double) tt.prob[i];
                if (tt.source[i] == TokenTree::SRC_LOOKUP) sub_lookup[i] = true;
                if (i > 0) {
                    const int p = tt.parent[i];
                    sub_mass[p] += sub_mass[i];
                    if (sub_lookup[i]) sub_lookup[p] = true;
                }
            }

            // Pick the fork point whose secondary children (all children except its best child) have the
            // smallest total expected-value mass (preferring to keep fork points that carry a lookup branch).
            int victim_fp = -1;
            int keep_child = -1;
            double best_loss = 1e30;
            bool best_drops_lookup = true;
            for (int u = 0; u < tt.n; ++u) {
                if (cc[u] <= 1) continue;
                int top_ch = -1;
                double top_mass = -1.0;
                double sec_mass = 0.0;
                bool any_sec_lookup = false;
                for (int v = u + 1; v < tt.n; ++v) {
                    if (tt.parent[v] != u) continue;
                    if (top_ch < 0 || sub_mass[v] > top_mass) {
                        top_ch = v;
                        top_mass = sub_mass[v];
                    }
                }
                for (int v = u + 1; v < tt.n; ++v) {
                    if (tt.parent[v] != u || v == top_ch) continue;
                    sec_mass += sub_mass[v];
                    if (sub_lookup[v]) any_sec_lookup = true;
                }
                const bool better = (victim_fp < 0) ||
                                    (!any_sec_lookup && best_drops_lookup) ||
                                    (any_sec_lookup == best_drops_lookup && sec_mass < best_loss);
                if (better) {
                    victim_fp = u;
                    keep_child = top_ch;
                    best_loss = sec_mass;
                    best_drops_lookup = any_sec_lookup;
                }
            }
            if (victim_fp < 0 || keep_child < 0) break;

            // Drop every descendant of victim_fp except those in keep_child's subtree.
            bool keep[TokenTree::MAX_NODES] = {};
            keep[0] = true;
            for (int i = 1; i < tt.n; ++i) {
                const int p = tt.parent[i];
                if (!keep[p]) {
                    keep[i] = false;
                } else if (p == victim_fp && i != keep_child) {
                    keep[i] = false;
                } else {
                    keep[i] = true;
                }
            }
            detail::compact_tree(tt, keep);
        }
    }

    // Clamp a TokenTree to max_nodes (<= 16), enforce <= max_fp (<= 3) fork points, convert to smallest-subtree-first
    // DFS-preorder Q4TreeSpec, and align TokenTree + primary/source metadata to the exact DFS node indices.
    static Q4TreeBuildResult finalize_dfs(const TokenTree & tt_in,
                                          const std::vector<int32_t> & primary_chain,
                                          int max_nodes,
                                          int max_fp) {
        Q4TreeBuildResult out;
        if (!tt_in.valid()) return out;
        const int lim = std::max(1, std::min(max_nodes, Q4TreeSpec::MAX_NODES));
        const int fp_lim = std::max(0, std::min(Q4TreeCfg::MAX_FORK_POINTS, max_fp));
        TokenTree work = tt_in.n > lim ? select_optimal_subtree(tt_in, lim) : tt_in;
        enforce_max_forks(work, fp_lim);
        if (work.n > lim) work = select_optimal_subtree(work, lim);

        int o2s[Q4TreeSpec::MAX_NODES] = {};
        int s2o[Q4TreeSpec::MAX_NODES] = {};
        if (!Q4TreeSpec::from_token_tree(work, out.spec, o2s, s2o)) {
            out.spec = Q4TreeSpec::linear(&work.tok[0], 1);
            out.tt.add_root(work.tok[0]);
            out.is_primary[0] = true;
            out.source[0] = TokenTree::SRC_ROOT;
            out.fork_points = 0;
            return out;
        }

        out.tt.clear();
        out.tt.n = out.spec.n;
        int n_lk = 0;
        for (int i = 0; i < out.spec.n; ++i) {
            const int si = o2s[i];
            out.tt.tok[i]       = work.tok[si];
            out.tt.parent[i]    = out.spec.parent[i];
            out.tt.depth[i]     = out.spec.depth[i];
            out.tt.mask[i]      = (uint32_t) out.spec.anc_mask[i];
            out.tt.prob[i]      = work.prob[si];
            out.tt.cond_prob[i] = work.cond_prob[si];
            out.tt.source[i]    = work.source[si];
            out.source[i]       = work.source[si];
            out.is_primary[i]   = false;
            if (work.source[si] == TokenTree::SRC_LOOKUP) ++n_lk;
        }
        out.lookup_grafted = n_lk;
        out.fork_points = count_fork_points(out.spec);

        // Tag primary top-1 chain from root (0)
        int cur = 0;
        out.is_primary[0] = true;
        for (int32_t tk : primary_chain) {
            const int ch = out.spec.find_child(cur, tk);
            if (ch < 0) break;
            out.is_primary[ch] = true;
            cur = ch;
        }
        return out;
    }

    // Build an optimal <= 16-node DFS-preorder tree from DFlash-2 top-K [P][K] ids/probs
    // + optional Lookup / NgramStack / RepoIndex Branch B when cfg.hybrid is true.
    Q4TreeBuildResult build_dflash(int32_t root_tok,
                                   const int32_t * ids,
                                   const float * probs,
                                   int P,
                                   int K,
                                   const int32_t * lookup_toks = nullptr,
                                   int n_lookup = 0,
                                   int max_nodes_override = 0) const {
        const bool has_lk = cfg.hybrid && lookup_toks != nullptr && n_lookup > 0;
        const int lim = max_nodes_override > 0
                            ? std::max(1, std::min(max_nodes_override, Q4TreeSpec::MAX_NODES))
                            : cfg.effective_width(stats.ema_accept, has_lk);
        std::vector<std::vector<TreeCand>> pos_cands;
        std::vector<int32_t> primary;
        if (ids && probs && P > 0 && K > 0) {
            const int ku = std::min(K, cfg.branch_k);
            pos_cands.resize((size_t) P);
            primary.reserve((size_t) P);
            for (int r = 0; r < P; ++r) {
                pos_cands[(size_t) r].reserve((size_t) ku);
                int best_k = -1;
                float best_p = -1.0f;
                for (int k = 0; k < ku; ++k) {
                    const int32_t tid = ids[(size_t) r * K + k];
                    const float pr = probs[(size_t) r * K + k];
                    if (tid < 0) continue;
                    pos_cands[(size_t) r].push_back({tid, pr});
                    if (best_k < 0 || pr > best_p) { best_k = k; best_p = pr; }
                }
                if (best_k >= 0) primary.push_back(ids[(size_t) r * K + best_k]);
            }
        }
        TokenTree tt = build_optimal_tree(root_tok, pos_cands, lim, cfg.min_prob);
        if (has_lk) {
            (void) merge_hybrid_branch(tt, lookup_toks, n_lookup, lim, cfg.lookup_step_prob);
        }
        return finalize_dfs(tt, primary, lim, cfg.max_forks);
    }

    // Build an optimal <= 16-node DFS-preorder tree from an MTP linear chain + top-2 alternative forks
    // + optional Lookup / NgramStack / RepoIndex Branch B when cfg.hybrid is true.
    Q4TreeBuildResult build_mtp(int32_t root_tok,
                                const Q4MtpStepCand * steps,
                                int n_steps,
                                const int32_t * lookup_toks = nullptr,
                                int n_lookup = 0,
                                int max_nodes_override = 0) const {
        const bool has_lk = cfg.hybrid && lookup_toks != nullptr && n_lookup > 0;
        const int lim = max_nodes_override > 0
                            ? std::max(1, std::min(max_nodes_override, Q4TreeSpec::MAX_NODES))
                            : cfg.effective_width(stats.ema_accept, has_lk);

        TokenTree tt;
        tt.add_root(root_tok);
        std::vector<int32_t> primary;
        int spine_node[Q4TreeSpec::MAX_NODES + 1] = {};
        spine_node[0] = 0;
        int spine_len = 0;
        if (steps && n_steps > 0) {
            const int ms = std::min(n_steps, lim - 1);
            int cur = 0;
            for (int d = 0; d < ms && tt.n < lim; ++d) {
                if (steps[d].tok0 < 0) break;
                const float p0 = std::max(1e-3f, std::min(1.0f, std::isfinite(steps[d].prob0) ? steps[d].prob0 : 0.85f));
                const int nid = tt.add_child(cur, steps[d].tok0, p0, TokenTree::SRC_NEURAL);
                if (nid < 0) break;
                primary.push_back(steps[d].tok0);
                spine_node[d + 1] = nid;
                spine_len = d + 1;
                cur = nid;
            }

            // Rank candidate top-2 alternative fork sites by expected cumulative gain (prob[parent] * prob1).
            struct AltSite { int parent; int32_t tok; float cond_p; float gain; };
            std::vector<AltSite> alts;
            for (int d = 0; d < spine_len; ++d) {
                const Q4MtpStepCand & s = steps[d];
                if (s.tok1 < 0 || s.tok1 == s.tok0) continue;
                const float p1 = std::isfinite(s.prob1) ? std::max(0.0f, std::min(1.0f, s.prob1)) : 0.0f;
                if (p1 < cfg.mtp_alt_min_prob) continue;
                const int pnode = spine_node[d];
                const float gain = tt.prob[pnode] * p1;
                if (gain >= cfg.min_prob) alts.push_back({pnode, s.tok1, p1, gain});
            }
            std::sort(alts.begin(), alts.end(), [](const AltSite & a, const AltSite & b) {
                if (a.gain != b.gain) return a.gain > b.gain;
                return a.parent < b.parent;
            });
            // Reserve 1 fork point if a hybrid lookup branch will be grafted so total fork points stay <= cfg.max_forks.
            const int alt_cap = std::min(cfg.mtp_alt_forks, std::max(0, cfg.max_forks - (has_lk ? 1 : 0)));
            int added = 0;
            for (const AltSite & a : alts) {
                if (added >= alt_cap || tt.n >= lim) break;
                if (tt.add_child(a.parent, a.tok, a.cond_p, TokenTree::SRC_NEURAL) >= 0) ++added;
            }
        }
        if (has_lk) {
            (void) merge_hybrid_branch(tt, lookup_toks, n_lookup, lim, cfg.lookup_step_prob);
        }
        return finalize_dfs(tt, primary, lim, cfg.max_forks);
    }

    // ---- Lossless verification wrappers (exact src/core/tree_spec.h semantics) ----
    static Q4TreeVerifyOut annotate_verify(const Q4TreeBuildResult & built, const TreeVerifyResult & res) {
        Q4TreeVerifyOut out;
        out.res = res;
        for (int k = 1; k < res.n_nodes; ++k) {
            const int u = res.accepted_nodes[k];
            if (u >= 0 && u < built.spec.n) {
                if (!built.is_primary[u]) out.alt_recovered = true;
                if (built.source[u] == TokenTree::SRC_LOOKUP) out.lookup_recovered = true;
            }
        }
        return out;
    }

    static Q4TreeVerifyOut verify_greedy(const Q4TreeBuildResult & built, const int32_t * target_argmax) {
        return annotate_verify(built, verify_tree_greedy(built.tt, target_argmax));
    }

    static Q4TreeVerifyOut verify_greedy_logits(const Q4TreeBuildResult & built,
                                                const float * target_logits,
                                                int vocab,
                                                int64_t stride = 0) {
        return annotate_verify(built, verify_tree_greedy(built.tt, target_logits, vocab, stride));
    }

    static Q4TreeVerifyOut verify_sampled(const Q4TreeBuildResult & built,
                                          const float * target_probs,
                                          int vocab,
                                          uint64_t & rng_state,
                                          int64_t stride = 0,
                                          const float * draft_probs = nullptr) {
        return annotate_verify(built, verify_tree_sampled(built.tt, target_probs, vocab, rng_state, stride, draft_probs));
    }

    static Q4TreeVerifyOut verify_sampled_logits(const Q4TreeBuildResult & built,
                                                 const float * target_logits,
                                                 int vocab,
                                                 float temperature,
                                                 uint64_t & rng_state,
                                                 int64_t stride = 0,
                                                 const float * draft_probs = nullptr) {
        return annotate_verify(built, verify_tree_sampled_logits(built.tt, target_logits, vocab, temperature, rng_state, stride, draft_probs));
    }
};

} // namespace g9
