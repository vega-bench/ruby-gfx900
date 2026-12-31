#pragma once
// Reusable C++17 token-tree speculation core (zero HIP dependency):
//   - TokenTree (up to 24 nodes): flat topological tree with parent indices, depths, uint32_t causal ancestor
//     bitmasks, and cumulative/conditional branch probabilities.
//   - build_optimal_tree / build_optimal_tree_seq / select_optimal_subtree: globally optimal N-node subtree
//     selection maximizing E[accepted tokens] = sum_{v} prod_{u on path(root..v)} p(u).
//   - merge_hybrid_branch: grafts a lookup / repo-index draft chain onto a shared prefix (or root) when it diverges
//     from the neural drafter, pruning lowest-probability unprotected leaves to stay within max_nodes.
//   - verify_tree_greedy & verify_tree_sampled: exact greedy verification (bit-equivalent to sequential greedy) and
//     exact Leviathan/Miao SpecInfer lossless tree rejection sampling (both deterministic-proposal trees and
//     stochastic draft-distribution trees).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <queue>
#include <vector>

namespace g9 {

struct TreeCand {
    int32_t tok = -1;
    float prob = 0.0f;
};

struct TokenTree {
    static constexpr int MAX_NODES = 24;

    enum Source : uint8_t {
        SRC_ROOT   = 0,
        SRC_NEURAL = 1,
        SRC_LOOKUP = 2,
    };

    int n = 0;                          // active nodes in [0, MAX_NODES]
    int32_t  tok[MAX_NODES]       = {}; // token id at each node (node 0 = root / pending token)
    int32_t  parent[MAX_NODES]    = {}; // parent index (-1 for root 0, strictly < i for i > 0)
    int32_t  depth[MAX_NODES]     = {}; // depth from root (0 for root)
    uint32_t mask[MAX_NODES]      = {}; // causal ancestor bitmask (bit u set iff u is ancestor of i or u == i)
    float    prob[MAX_NODES]      = {}; // cumulative branch probability: prod_{u on path(root..i)} p(u)
    float    cond_prob[MAX_NODES] = {}; // conditional probability p(i | parent(i)) (1.0 for root)
    uint8_t  source[MAX_NODES]    = {}; // Source tag (root / neural / lookup)

    void clear() {
        n = 0;
        std::memset(tok, 0, sizeof(tok));
        std::memset(parent, 0, sizeof(parent));
        std::memset(depth, 0, sizeof(depth));
        std::memset(mask, 0, sizeof(mask));
        std::memset(prob, 0, sizeof(prob));
        std::memset(cond_prob, 0, sizeof(cond_prob));
        std::memset(source, 0, sizeof(source));
    }

    int add_root(int32_t root_tok) {
        clear();
        tok[0]       = root_tok;
        parent[0]    = -1;
        depth[0]     = 0;
        mask[0]      = 1u;
        prob[0]      = 1.0f;
        cond_prob[0] = 1.0f;
        source[0]    = SRC_ROOT;
        n            = 1;
        return 0;
    }

    int add_child(int parent_idx, int32_t token, float p_cond, uint8_t src = SRC_NEURAL) {
        if (n <= 0 || n >= MAX_NODES) return -1;
        if (parent_idx < 0 || parent_idx >= n) return -1;
        if (token < 0) return -1;
        if (find_child(parent_idx, token) >= 0) return -1;
        const float pc = std::max(0.0f, std::min(1.0f, std::isfinite(p_cond) ? p_cond : 0.0f));
        const int id   = n++;
        tok[id]        = token;
        parent[id]     = parent_idx;
        depth[id]      = depth[parent_idx] + 1;
        mask[id]       = mask[parent_idx] | (1u << id);
        cond_prob[id]  = pc;
        prob[id]       = prob[parent_idx] * pc;
        source[id]     = src;
        return id;
    }

    int find_child(int parent_idx, int32_t token) const {
        for (int i = parent_idx + 1; i < n; ++i) {
            if (parent[i] == parent_idx && tok[i] == token) return i;
        }
        return -1;
    }

    void children_of(int parent_idx, int * out, int & count) const {
        count = 0;
        for (int i = parent_idx + 1; i < n; ++i) {
            if (parent[i] == parent_idx) out[count++] = i;
        }
    }

    bool is_leaf(int idx) const {
        if (idx < 0 || idx >= n) return false;
        for (int i = idx + 1; i < n; ++i) {
            if (parent[i] == idx) return false;
        }
        return true;
    }

    bool attends(int q_node, int kv_node) const {
        if (q_node < 0 || q_node >= n || kv_node < 0 || kv_node >= n) return false;
        return ((mask[q_node] >> kv_node) & 1u) != 0u;
    }

    // Expected accepted draft tokens (excluding root / bonus token): sum_{v >= 1} prob[v]
    float expected_draft_tokens() const {
        double s = 0.0;
        for (int i = 1; i < n; ++i) s += (double) prob[i];
        return (float) s;
    }

    // Expected total emitted tokens in one verify pass (including bonus token): 1 + sum_{v >= 1} prob[v] = sum_{v >= 0} prob[v]
    float expected_total_tokens() const {
        double s = 0.0;
        for (int i = 0; i < n; ++i) s += (double) prob[i];
        return (float) s;
    }

    int max_depth() const {
        int d = 0;
        for (int i = 0; i < n; ++i) d = std::max(d, depth[i]);
        return d;
    }

    void recompute_masks_and_depths() {
        if (n <= 0) return;
        parent[0] = -1;
        depth[0]  = 0;
        mask[0]   = 1u;
        prob[0]   = 1.0f;
        for (int i = 1; i < n; ++i) {
            const int p = parent[i];
            depth[i]    = depth[p] + 1;
            mask[i]     = mask[p] | (1u << i);
        }
    }

    bool valid() const {
        if (n < 1 || n > MAX_NODES) return false;
        if (parent[0] != -1 || depth[0] != 0 || mask[0] != 1u) return false;
        for (int i = 1; i < n; ++i) {
            const int p = parent[i];
            if (p < 0 || p >= i) return false;
            if (depth[i] != depth[p] + 1) return false;
            if (mask[i] != (mask[p] | (1u << i))) return false;
            if (tok[i] < 0) return false;
            if (!(prob[i] >= 0.0f && prob[i] <= 1.0001f)) return false;
            // No duplicate sibling tokens under the same parent
            for (int j = p + 1; j < i; ++j) {
                if (parent[j] == p && tok[j] == tok[i]) return false;
            }
        }
        return true;
    }
};

namespace detail {

inline uint64_t tree_rng_next(uint64_t & state) {
    // SplitMix64: fast, stateless-seed friendly, passes BigCrush
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

inline double tree_rng_uniform(uint64_t & state) {
    return (double) (tree_rng_next(state) >> 11) * (1.0 / 9007199254740992.0);
}

// Clean and deduplicate candidate list for one expansion site, sorted by descending prob
inline std::vector<TreeCand> sanitize_cands(const TreeCand * cands, int count) {
    std::vector<TreeCand> out;
    if (!cands || count <= 0) return out;
    out.reserve((size_t) count);
    for (int i = 0; i < count; ++i) {
        if (cands[i].tok < 0) continue;
        float p = std::isfinite(cands[i].prob) ? cands[i].prob : 0.0f;
        p = std::max(0.0f, std::min(1.0f, p));
        if (p <= 0.0f) continue;
        bool merged = false;
        for (auto & e : out) {
            if (e.tok == cands[i].tok) {
                e.prob = std::max(e.prob, p);
                merged = true;
                break;
            }
        }
        if (!merged) out.push_back({cands[i].tok, p});
    }
    std::sort(out.begin(), out.end(), [](const TreeCand & a, const TreeCand & b) {
        if (a.prob != b.prob) return a.prob > b.prob;
        return a.tok < b.tok;
    });
    return out;
}

struct FrontierItem {
    int parent;
    int depth;
    int32_t tok;
    float cond_prob;
    float cum_prob;
};

struct FrontierCmp {
    bool operator()(const FrontierItem & a, const FrontierItem & b) const {
        if (a.cum_prob != b.cum_prob) return a.cum_prob < b.cum_prob; // max-heap on cum_prob
        if (a.depth != b.depth) return a.depth > b.depth;             // tie-break: shallower first
        if (a.parent != b.parent) return a.parent > b.parent;
        return a.tok > b.tok;
    }
};

// Compact a TokenTree by keeping nodes where keep[i] == true (keep[0] must be true).
// Preserves topological order (parent < child) and recomputes depth & mask bitmasks.
inline void compact_tree(TokenTree & tree, const bool (&keep)[TokenTree::MAX_NODES]) {
    int remap[TokenTree::MAX_NODES];
    std::fill(remap, remap + TokenTree::MAX_NODES, -1);
    TokenTree next;
    next.clear();
    for (int i = 0; i < tree.n; ++i) {
        if (!keep[i]) continue;
        const int ni = next.n++;
        remap[i] = ni;
        next.tok[ni]       = tree.tok[i];
        next.parent[ni]    = i == 0 ? -1 : remap[tree.parent[i]];
        next.prob[ni]      = tree.prob[i];
        next.cond_prob[ni] = tree.cond_prob[i];
        next.source[ni]    = tree.source[i];
    }
    next.recompute_masks_and_depths();
    tree = next;
}

} // namespace detail

// Optimal N-node subtree builder for parallel / factorized drafters (e.g., DFlash-2, Medusa):
// Given per-position top-K candidates pos_cands[d] for draft depth d = 0..D-1 (tree depth d + 1),
// selects the N-node rooted subtree (N <= TokenTree::MAX_NODES, e.g. N in {4, 6, 8, 12, 16}) that
// globally maximizes E[accepted tokens] = sum_{v} prod_{u on path(root..v)} p(u).
// Because 0 <= p <= 1 implies prob(child) <= prob(parent), best-first frontier expansion is provably exact.
inline TokenTree build_optimal_tree(int32_t root_tok,
                                    const std::vector<std::vector<TreeCand>> & pos_cands,
                                    int max_nodes,
                                    float min_prob = 0.0f) {
    TokenTree tree;
    const int limit = std::max(1, std::min(max_nodes, TokenTree::MAX_NODES));
    tree.add_root(root_tok);
    if (limit == 1 || pos_cands.empty()) return tree;

    const int n_pos = (int) pos_cands.size();
    std::vector<std::vector<TreeCand>> clean((size_t) n_pos);
    for (int d = 0; d < n_pos; ++d) {
        clean[d] = detail::sanitize_cands(pos_cands[d].data(), (int) pos_cands[d].size());
    }

    std::priority_queue<detail::FrontierItem, std::vector<detail::FrontierItem>, detail::FrontierCmp> pq;
    auto push_children = [&](int u) {
        const int d = tree.depth[u];
        if (d >= n_pos) return;
        for (const TreeCand & c : clean[d]) {
            const float cp = tree.prob[u] * c.prob;
            if (cp >= min_prob && cp > 0.0f) {
                pq.push({u, d + 1, c.tok, c.prob, cp});
            }
        }
    };

    push_children(0);
    while (tree.n < limit && !pq.empty()) {
        const detail::FrontierItem top = pq.top();
        pq.pop();
        if (tree.find_child(top.parent, top.tok) >= 0) continue;
        const int id = tree.add_child(top.parent, top.tok, top.cond_prob, TokenTree::SRC_NEURAL);
        if (id >= 0 && tree.n < limit) {
            push_children(id);
        }
    }
    return tree;
}

// Flat-buffer overload for zero-overhead callers: pos_cands has shape [n_pos, stride_k].
inline TokenTree build_optimal_tree(int32_t root_tok,
                                    const TreeCand * pos_cands,
                                    int n_pos,
                                    int stride_k,
                                    int max_nodes,
                                    float min_prob = 0.0f) {
    std::vector<std::vector<TreeCand>> v;
    if (pos_cands && n_pos > 0 && stride_k > 0) {
        v.resize((size_t) n_pos);
        for (int d = 0; d < n_pos; ++d) {
            v[d].assign(pos_cands + (size_t) d * (size_t) stride_k,
                        pos_cands + (size_t) (d + 1) * (size_t) stride_k);
        }
    }
    return build_optimal_tree(root_tok, v, max_nodes, min_prob);
}

// Optimal N-node subtree builder for sequential / autoregressive drafters (e.g., MTP heads, draft models):
// Lazily calls expand_fn(path_toks, path_len, out_cands) ONLY when a node enters the tree, where path_toks[0]
// is root_tok and path_toks[path_len - 1] is the node being expanded. Because prob(child) <= prob(parent),
// lazy best-first expansion is provably globally optimal and minimizes drafter invocations.
inline TokenTree build_optimal_tree_seq(
    int32_t root_tok,
    const std::function<void(const int32_t * path, int path_len, std::vector<TreeCand> & out)> & expand_fn,
    int max_nodes,
    int max_depth = 16,
    float min_prob = 0.0f) {
    TokenTree tree;
    const int limit = std::max(1, std::min(max_nodes, TokenTree::MAX_NODES));
    tree.add_root(root_tok);
    if (limit == 1 || !expand_fn || max_depth <= 0) return tree;

    std::priority_queue<detail::FrontierItem, std::vector<detail::FrontierItem>, detail::FrontierCmp> pq;
    std::vector<TreeCand> raw_cands;
    int32_t path_buf[TokenTree::MAX_NODES];

    auto expand_node = [&](int u) {
        if (tree.depth[u] >= max_depth) return;
        // Reconstruct root..u token path
        int len = tree.depth[u] + 1;
        int cur = u;
        for (int k = len - 1; k >= 0; --k) {
            path_buf[k] = tree.tok[cur];
            cur = tree.parent[cur];
        }
        raw_cands.clear();
        expand_fn(path_buf, len, raw_cands);
        const auto clean = detail::sanitize_cands(raw_cands.data(), (int) raw_cands.size());
        for (const TreeCand & c : clean) {
            const float cp = tree.prob[u] * c.prob;
            if (cp >= min_prob && cp > 0.0f) {
                pq.push({u, tree.depth[u] + 1, c.tok, c.prob, cp});
            }
        }
    };

    expand_node(0);
    while (tree.n < limit && !pq.empty()) {
        const detail::FrontierItem top = pq.top();
        pq.pop();
        if (tree.find_child(top.parent, top.tok) >= 0) continue;
        const int id = tree.add_child(top.parent, top.tok, top.cond_prob, TokenTree::SRC_NEURAL);
        if (id >= 0 && tree.n < limit) {
            expand_node(id);
        }
    }
    return tree;
}

// Exact Tree-Knapsack DP selector: given ANY candidate TokenTree (even with arbitrary non-monotonic node values
// in prob[]), selects the exact N-node rooted subtree maximizing sum_{v in S} prob[v].
// Runs in O(M * N^2) with M, N <= 24 (< 15k ops).
inline TokenTree select_optimal_subtree(const TokenTree & src, int max_nodes) {
    if (src.n <= 0) return TokenTree{};
    const int limit = std::max(1, std::min({max_nodes, src.n, TokenTree::MAX_NODES}));
    if (limit >= src.n) return src;

    const int M = src.n;
    std::vector<std::vector<int>> ch((size_t) M);
    for (int i = 1; i < M; ++i) ch[src.parent[i]].push_back(i);

    constexpr double NEG_INF = -1e30;
    // dp[u][k] = max sum of prob in a k-node rooted subtree rooted at u (k >= 1)
    std::vector<std::vector<double>> dp((size_t) M, std::vector<double>((size_t) (limit + 1), NEG_INF));
    // take[u][ci][k] = how many nodes allocated to child ch[u][ci] when total for u after first ci+1 children is k
    std::vector<std::vector<std::vector<int>>> take((size_t) M);
    std::vector<int> sub_sz((size_t) M, 1);

    for (int u = M - 1; u >= 0; --u) {
        dp[u][1] = (double) src.prob[u];
        int cur_max = 1;
        const int nc = (int) ch[u].size();
        take[u].assign((size_t) nc, std::vector<int>((size_t) (limit + 1), 0));
        for (int ci = 0; ci < nc; ++ci) {
            const int v = ch[u][ci];
            const int vmax = std::min(sub_sz[v], limit - 1);
            const int next_max = std::min(limit, cur_max + vmax);
            std::vector<double> ndp((size_t) (limit + 1), NEG_INF);
            for (int a = 1; a <= cur_max; ++a) {
                if (dp[u][a] <= NEG_INF * 0.5) continue;
                // Option 0: take 0 nodes from child v
                if (dp[u][a] > ndp[a]) {
                    ndp[a] = dp[u][a];
                    take[u][ci][a] = 0;
                }
                // Option b >= 1: take b nodes from child v
                for (int b = 1; b <= vmax && a + b <= next_max; ++b) {
                    if (dp[v][b] <= NEG_INF * 0.5) continue;
                    const double cand = dp[u][a] + dp[v][b];
                    if (cand > ndp[a + b]) {
                        ndp[a + b] = cand;
                        take[u][ci][a + b] = b;
                    }
                }
            }
            dp[u].swap(ndp);
            cur_max = next_max;
        }
        sub_sz[u] = cur_max;
    }

    // Pick best k <= limit (always limit when probs >= 0, or smaller if any prob < 0)
    int best_k = 1;
    for (int k = 2; k <= limit; ++k) {
        if (dp[0][k] > dp[0][best_k]) best_k = k;
    }

    bool keep[TokenTree::MAX_NODES] = {};
    std::function<void(int, int)> reconstruct = [&](int u, int k) {
        if (k <= 0) return;
        keep[u] = true;
        int rem = k;
        for (int ci = (int) ch[u].size() - 1; ci >= 0; --ci) {
            const int b = take[u][ci][rem];
            if (b > 0) {
                reconstruct(ch[u][ci], b);
                rem -= b;
            }
        }
    };
    reconstruct(0, best_k);

    TokenTree out = src;
    detail::compact_tree(out, keep);
    return out;
}

// Grafts a lookup / repo-index draft chain onto `tree` at the point where it diverges from the existing tree
// (sharing any matching prefix from root!). If grafting would exceed `max_nodes`, repeatedly prunes the
// lowest-probability unprotected leaf (preserving root, the shared prefix, newly grafted lookup nodes, and
// at least the top-probability neural child at the divergence point when max_nodes >= depth + 3).
// Returns the number of newly added lookup nodes.
inline int merge_hybrid_branch(TokenTree & tree,
                               const int32_t * lookup_toks,
                               int n_lookup,
                               int max_nodes,
                               float lookup_step_prob = 0.85f) {
    if (tree.n <= 0 || !lookup_toks || n_lookup <= 0) return 0;
    const int limit = std::max(1, std::min(max_nodes, TokenTree::MAX_NODES));

    // Truncate lookup chain before any negative sentinel/image token
    int valid_len = 0;
    while (valid_len < n_lookup && lookup_toks[valid_len] >= 0) ++valid_len;
    if (valid_len == 0) return 0;

    const float step_p = std::max(1e-4f, std::min(1.0f, std::isfinite(lookup_step_prob) ? lookup_step_prob : 0.85f));

    // Walk longest shared prefix from root (0)
    int cur = 0;
    int idx = 0;
    bool protected_node[TokenTree::MAX_NODES] = {};
    protected_node[0] = true;
    while (idx < valid_len) {
        const int ch = tree.find_child(cur, lookup_toks[idx]);
        if (ch < 0) break;
        cur = ch;
        protected_node[cur] = true;
        ++idx;
    }

    // Protect the single highest-probability existing neural child at `cur` (when budget allows a true 2-branch fork)
    if (limit >= tree.depth[cur] + 3) {
        int best_neural = -1;
        for (int i = cur + 1; i < tree.n; ++i) {
            if (tree.parent[i] == cur) {
                if (best_neural < 0 || tree.prob[i] > tree.prob[best_neural]) best_neural = i;
            }
        }
        if (best_neural >= 0) protected_node[best_neural] = true;
    }

    // Helper: prune one lowest-probability unprotected leaf from `tree` and update `cur` & `protected_node`
    auto prune_one_leaf = [&]() -> bool {
        int victim = -1;
        for (int i = 1; i < tree.n; ++i) {
            if (protected_node[i]) continue;
            if (!tree.is_leaf(i)) continue;
            if (victim < 0 || tree.prob[i] < tree.prob[victim] ||
                (tree.prob[i] == tree.prob[victim] && tree.depth[i] > tree.depth[victim])) {
                victim = i;
            }
        }
        if (victim < 0) return false;
        bool keep[TokenTree::MAX_NODES] = {};
        for (int i = 0; i < tree.n; ++i) keep[i] = (i != victim);

        // Remap `cur` and `protected_node` across compaction
        int new_idx[TokenTree::MAX_NODES];
        int ni = 0;
        bool next_prot[TokenTree::MAX_NODES] = {};
        for (int i = 0; i < tree.n; ++i) {
            if (keep[i]) {
                new_idx[i] = ni;
                next_prot[ni] = protected_node[i];
                ++ni;
            } else {
                new_idx[i] = -1;
            }
        }
        detail::compact_tree(tree, keep);
        cur = new_idx[cur];
        std::memcpy(protected_node, next_prot, sizeof(protected_node));
        return true;
    };

    // If tree is already over `limit`, prune down first
    while (tree.n > limit) {
        if (!prune_one_leaf()) break;
    }

    // If entire lookup chain already existed in the tree, nothing new to graft
    if (idx >= valid_len) return 0;

    int grafted = 0;
    for (; idx < valid_len; ++idx) {
        if (tree.n >= limit) {
            if (!prune_one_leaf()) break;
        }
        if (tree.n >= limit) break;
        const int nid = tree.add_child(cur, lookup_toks[idx], step_p, TokenTree::SRC_LOOKUP);
        if (nid < 0) break;
        protected_node[nid] = true;
        cur = nid;
        ++grafted;
    }
    return grafted;
}

struct TreeVerifyResult {
    int n_nodes = 0;                                // number of nodes on accepted path including root (= n_accepted + 1)
    int n_accepted = 0;                             // number of accepted draft tokens (not including bonus_token)
    int accepted_nodes[TokenTree::MAX_NODES] = {};  // node indices [0, v1, ..., vk] for KV-cache compaction
    int32_t accepted_tokens[TokenTree::MAX_NODES] = {}; // accepted draft tokens [tok(v1), ..., tok(vk)]
    int32_t bonus_token = -1;                       // final token from target at last_node
    int last_node = 0;                              // index of the last accepted node in tree

    // All new tokens emitted in this verify step: accepted_tokens[0..n_accepted-1] followed by bonus_token
    std::vector<int32_t> emitted_tokens() const {
        std::vector<int32_t> v;
        v.reserve((size_t) n_accepted + (bonus_token >= 0 ? 1u : 0u));
        for (int i = 0; i < n_accepted; ++i) v.push_back(accepted_tokens[i]);
        if (bonus_token >= 0) v.push_back(bonus_token);
        return v;
    }
};

// Greedy tree verification using precomputed per-node target argmax tokens [tree.n].
inline TreeVerifyResult verify_tree_greedy(const TokenTree & tree, const int32_t * target_argmax) {
    TreeVerifyResult res;
    if (tree.n <= 0 || !target_argmax) return res;
    int cur = 0;
    res.accepted_nodes[0] = 0;
    res.n_nodes = 1;
    res.n_accepted = 0;
    while (true) {
        const int32_t tgt = target_argmax[cur];
        const int ch = tree.find_child(cur, tgt);
        if (ch >= 0) {
            res.accepted_tokens[res.n_accepted++] = tgt;
            res.accepted_nodes[res.n_nodes++] = ch;
            cur = ch;
        } else {
            res.bonus_token = tgt;
            res.last_node = cur;
            break;
        }
    }
    return res;
}

// Greedy tree verification directly from target logits [tree.n, stride] (only scans visited nodes along the accepted path).
inline TreeVerifyResult verify_tree_greedy(const TokenTree & tree,
                                           const float * target_logits,
                                           int vocab,
                                           int64_t stride = 0) {
    TreeVerifyResult res;
    if (tree.n <= 0 || !target_logits || vocab <= 0) return res;
    const int64_t st = stride > 0 ? stride : (int64_t) vocab;

    auto argmax_at = [&](int node) -> int32_t {
        const float * row = target_logits + (int64_t) node * st;
        int32_t best = 0;
        float best_v = row[0];
        for (int i = 1; i < vocab; ++i) {
            if (row[i] > best_v) {
                best_v = row[i];
                best = i;
            }
        }
        return best;
    };

    int cur = 0;
    res.accepted_nodes[0] = 0;
    res.n_nodes = 1;
    res.n_accepted = 0;
    while (true) {
        const int32_t tgt = argmax_at(cur);
        const int ch = tree.find_child(cur, tgt);
        if (ch >= 0) {
            res.accepted_tokens[res.n_accepted++] = tgt;
            res.accepted_nodes[res.n_nodes++] = ch;
            cur = ch;
        } else {
            res.bonus_token = tgt;
            res.last_node = cur;
            break;
        }
    }
    return res;
}

namespace detail {

inline int32_t sample_categorical(const std::vector<double> & p, double total, uint64_t & rng_state) {
    const int V = (int) p.size();
    if (V <= 0) return -1;
    if (total <= 0.0) {
        int32_t best = 0;
        for (int i = 1; i < V; ++i) if (p[i] > p[best]) best = i;
        return best;
    }
    const double u = tree_rng_uniform(rng_state) * total;
    double acc = 0.0;
    int32_t last_nz = 0;
    for (int i = 0; i < V; ++i) {
        if (p[i] > 0.0) {
            last_nz = i;
            acc += p[i];
            if (u < acc) return i;
        }
    }
    return last_nz;
}

} // namespace detail

// Exact lossless tree rejection sampling (Leviathan et al. 2023 / Miao et al. SpecInfer Algorithm 1):
//   - target_probs: [tree.n, stride] probability distributions P(x | path(root..u)) for every tree node u.
//   - draft_probs:
//       * nullptr (default): deterministic / fixed-proposal tree (e.g. top-K DFlash-2, lookup, hybrid merge).
//         Each child c_i is a point-mass proposal Q_i = delta_{tok(c_i)}; SpecInfer residual rejection accepts c_i
//         with exact residual probability R[tok(c_i)] / Z, zeros R[tok(c_i)] on rejection, and samples bonus_token
//         from the remaining mass R / Z. Provably exact: Pr[emitted_token = x] == P(x) for every x.
//       * non-null: [tree.n, stride] full draft probability distributions Q_c(0..vocab-1) from which each child c
//         was stochastically sampled. Runs exact SpecInfer Algorithm 1: accept c_i with min(1, P_cur[t] / Q_c[t]),
//         update P_cur <- norm(max(0, P_cur - Q_c)) on rejection, and sample bonus_token from final P_cur.
inline TreeVerifyResult verify_tree_sampled(const TokenTree & tree,
                                            const float * target_probs,
                                            int vocab,
                                            uint64_t & rng_state,
                                            int64_t stride = 0,
                                            const float * draft_probs = nullptr) {
    TreeVerifyResult res;
    if (tree.n <= 0 || !target_probs || vocab <= 0) return res;
    const int64_t st = stride > 0 ? stride : (int64_t) vocab;

    int cur = 0;
    res.accepted_nodes[0] = 0;
    res.n_nodes = 1;
    res.n_accepted = 0;

    std::vector<double> residual((size_t) vocab);
    int children[TokenTree::MAX_NODES];

    while (true) {
        const float * prow = target_probs + (int64_t) cur * st;
        double Z = 0.0;
        for (int i = 0; i < vocab; ++i) {
            const double v = (prow[i] > 0.0f && std::isfinite(prow[i])) ? (double) prow[i] : 0.0;
            residual[i] = v;
            Z += v;
        }
        if (Z > 0.0) {
            const double inv_z = 1.0 / Z;
            for (int i = 0; i < vocab; ++i) residual[i] *= inv_z;
            Z = 1.0;
        }

        int n_ch = 0;
        tree.children_of(cur, children, n_ch);

        int accepted_child = -1;
        if (!draft_probs) {
            // Deterministic proposal tree: Q_i = delta_{tok(c_i)}
            for (int ci = 0; ci < n_ch; ++ci) {
                const int c = children[ci];
                const int32_t t = tree.tok[c];
                if (t < 0 || t >= vocab || Z <= 0.0) continue;
                const double pt = residual[t];
                const double alpha = std::min(1.0, pt / Z);
                if (detail::tree_rng_uniform(rng_state) < alpha) {
                    accepted_child = c;
                    break;
                }
                Z -= pt;
                residual[t] = 0.0;
            }
        } else {
            // Stochastic draft-distribution tree: exact SpecInfer Algorithm 1
            for (int ci = 0; ci < n_ch; ++ci) {
                const int c = children[ci];
                const int32_t t = tree.tok[c];
                const float * qrow = draft_probs + (int64_t) c * st;
                if (t < 0 || t >= vocab || Z <= 0.0) continue;
                const double pt = residual[t];
                const double qt = (qrow[t] > 0.0f && std::isfinite(qrow[t])) ? (double) qrow[t] : 0.0;
                const double alpha = qt > 0.0 ? std::min(1.0, pt / qt) : (pt > 0.0 ? 1.0 : 0.0);
                if (detail::tree_rng_uniform(rng_state) < alpha) {
                    accepted_child = c;
                    break;
                }
                double next_z = 0.0;
                for (int i = 0; i < vocab; ++i) {
                    const double qv = (qrow[i] > 0.0f && std::isfinite(qrow[i])) ? (double) qrow[i] : 0.0;
                    const double d = residual[i] - qv;
                    residual[i] = d > 0.0 ? d : 0.0;
                    next_z += residual[i];
                }
                if (next_z > 0.0) {
                    const double inv_nz = 1.0 / next_z;
                    for (int i = 0; i < vocab; ++i) residual[i] *= inv_nz;
                    Z = 1.0;
                } else {
                    Z = 0.0;
                }
            }
        }

        if (accepted_child >= 0) {
            res.accepted_tokens[res.n_accepted++] = tree.tok[accepted_child];
            res.accepted_nodes[res.n_nodes++] = accepted_child;
            cur = accepted_child;
        } else {
            // If numerical rounding emptied residual (e.g., sum of rejected children == 1.0), fall back to prow
            if (Z <= 1e-15) {
                double fz = 0.0;
                for (int i = 0; i < vocab; ++i) {
                    const double v = (prow[i] > 0.0f && std::isfinite(prow[i])) ? (double) prow[i] : 0.0;
                    residual[i] = v;
                    fz += v;
                }
                Z = fz;
            }
            res.bonus_token = detail::sample_categorical(residual, Z, rng_state);
            res.last_node = cur;
            break;
        }
    }
    return res;
}

// Convenience wrapper: verify directly from target logits [tree.n, stride] with temperature.
// temperature <= 0.0f dispatches to exact greedy verification.
inline TreeVerifyResult verify_tree_sampled_logits(const TokenTree & tree,
                                                   const float * target_logits,
                                                   int vocab,
                                                   float temperature,
                                                   uint64_t & rng_state,
                                                   int64_t stride = 0,
                                                   const float * draft_probs = nullptr) {
    if (temperature <= 0.0f) return verify_tree_greedy(tree, target_logits, vocab, stride);
    if (tree.n <= 0 || !target_logits || vocab <= 0) return TreeVerifyResult{};
    const int64_t st = stride > 0 ? stride : (int64_t) vocab;

    std::vector<float> probs((size_t) tree.n * (size_t) vocab, 0.0f);
    const double inv_t = 1.0 / (double) temperature;
    for (int u = 0; u < tree.n; ++u) {
        const float * row = target_logits + (int64_t) u * st;
        float * out = probs.data() + (size_t) u * (size_t) vocab;
        float mx = row[0];
        for (int i = 1; i < vocab; ++i) if (row[i] > mx) mx = row[i];
        double sum = 0.0;
        for (int i = 0; i < vocab; ++i) {
            const double e = std::exp(((double) row[i] - (double) mx) * inv_t);
            out[i] = (float) e;
            sum += e;
        }
        const float inv_s = sum > 0.0 ? (float) (1.0 / sum) : 0.0f;
        for (int i = 0; i < vocab; ++i) out[i] *= inv_s;
    }
    return verify_tree_sampled(tree, probs.data(), vocab, rng_state, (int64_t) vocab, draft_probs);
}

} // namespace g9
