// Wave 24 Track B: Drop-in server integration helpers for Grammar Jump-Forward,
// Grammar-Filtered Speculative Drafting, and Finite Grammar Branch Token-Tree Injection.
//
// Designed to wire into tools/g9-server.cpp (Qwen4, NemoChonk) and tools/g9-server-glimmer.inc
// (Muse Glimmer) cleanly with < 40 lines per call site while preserving 100% lossless verify_n semantics.
#pragma once

#include "grammar_spec.h"
#include "text.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

struct g9_grammar_stats {
    long cycles         = 0;   // constrained speculative cycles inspected
    long jump_hits      = 0;   // cycles where forced-span tokens were injected or extended
    long jump_tokens    = 0;   // total forced-span tokens added into verify drafts
    long jump_extended  = 0;   // forced-span tokens appended after a matching drafter prefix
    long filter_calls   = 0;   // drafter sequences checked against active grammar
    long filter_trimmed = 0;   // grammar-disallowed draft tokens stripped before GPU verify
    long branch_hits    = 0;   // cycles where finite grammar choice branches were built
    long branch_total   = 0;   // total branch paths emitted across branch_hits

    bool any() const {
        return jump_hits > 0 || filter_trimmed > 0 || branch_hits > 0;
    }

    void merge(const g9_grammar_stats & o) {
        cycles         += o.cycles;
        jump_hits      += o.jump_hits;
        jump_tokens    += o.jump_tokens;
        jump_extended  += o.jump_extended;
        filter_calls   += o.filter_calls;
        filter_trimmed += o.filter_trimmed;
        branch_hits    += o.branch_hits;
        branch_total   += o.branch_total;
    }

    std::string summary() const {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "grammar-spec: %ld cycles, jump %ld hits (%ld toks, %ld ext), "
                      "filter %ld calls (%ld trimmed), branch %ld hits (%ld paths)",
                      cycles, jump_hits, jump_tokens, jump_extended,
                      filter_calls, filter_trimmed, branch_hits, branch_total);
        return std::string(buf);
    }

    void log(const char * tag = "g9-server") const {
        if (!any()) return;
        std::fprintf(stderr, "%s: %s\n", tag, summary().c_str());
    }
};

inline bool g9_grammar_spec_enabled(const g9::GrammarSpecCfg & cfg = g9::GrammarSpecCfg::cached()) {
    return cfg.any();
}

// Whether speculation should remain active under a request's grammar (e.g. re-enabling NemoChonk
// speculation under `!grammar_lazy` response_format / tool_choice:required when jump or filter is on).
inline bool g9_grammar_allow_spec(
        bool                       has_grammar,
        bool                       grammar_lazy,
        const g9::GrammarSpecCfg & cfg = g9::GrammarSpecCfg::cached()) {
    if (!has_grammar || grammar_lazy) return true;
    return cfg.jump || cfg.filter;
}

// Augment/filter a linear draft buffer `drafts[0..n_drafts-1]` (capacity `max_drafts`) using the live
// Sampler's grammar state. Returns the final draft count in [0, max_drafts].
//
// Behaviour (all 100% lossless because every returned token goes through GPU verify_n):
//   1. If G9_GRAMMAR_FILTER=1 and n_drafts > 0: truncate `drafts` at the first grammar-disallowed token.
//   2. If G9_GRAMMAR_JUMP=1:
//        - If n_drafts == 0 (no drafter, lookup miss, or filter rejected draft 0): fill up to
//          min(max_drafts, jump_max) tokens from `smp.grammar_forced_draft(...)`.
//        - If 0 < n_drafts < min(max_drafts, jump_max) and `drafts[0..n_drafts-1]` is a strict prefix
//          of `grammar_forced_draft(...)`: extend `drafts` with the remaining forced tokens.
inline int g9_grammar_augment_drafts(
        const g9::Sampler        & smp,
        int32_t                  * drafts,
        int                        n_drafts,
        int                        max_drafts,
        g9_grammar_stats         * stats        = nullptr,
        bool                     * from_grammar = nullptr,
        const g9::GrammarSpecCfg & cfg          = g9::GrammarSpecCfg::cached()) {
    if (from_grammar) *from_grammar = false;
    if (!drafts || max_drafts <= 0) return 0;

    int cur = std::max(0, std::min(n_drafts, max_drafts));
    if (!smp.constrained() || !cfg.any()) return cur;
    if (stats) ++stats->cycles;

    if (cfg.filter && cur > 0) {
        const int valid = smp.grammar_filter_draft(drafts, cur);
        if (stats) {
            ++stats->filter_calls;
            stats->filter_trimmed += (cur - valid);
        }
        cur = valid;
    }

    if (cfg.jump) {
        const int cap = std::min(max_drafts, cfg.jump_max);
        if (cap > 0 && cur < cap) {
            std::vector<int32_t> forced;
            if (smp.grammar_forced_draft(forced, cap) && !forced.empty()) {
                const int nf = std::min(cap, static_cast<int>(forced.size()));
                if (cur == 0) {
                    for (int i = 0; i < nf; ++i) drafts[i] = forced[static_cast<size_t>(i)];
                    if (stats) {
                        ++stats->jump_hits;
                        stats->jump_tokens += nf;
                    }
                    if (from_grammar) *from_grammar = true;
                    return nf;
                }
                if (nf > cur) {
                    bool prefix_match = true;
                    for (int i = 0; i < cur; ++i) {
                        if (drafts[i] != forced[static_cast<size_t>(i)]) {
                            prefix_match = false;
                            break;
                        }
                    }
                    if (prefix_match) {
                        const int added = nf - cur;
                        for (int i = cur; i < nf; ++i) drafts[i] = forced[static_cast<size_t>(i)];
                        if (stats) {
                            ++stats->jump_hits;
                            stats->jump_tokens   += added;
                            stats->jump_extended += added;
                        }
                        return nf;
                    }
                }
            }
        }
    }

    return cur;
}

// Engine-agnostic prefix-trie representation for Token-Tree speculative verification
// (mirrors GlTreeSpec / Qwen4 tree verify: node 0 = pending root, parent[i] < i for all i > 0).
struct g9_grammar_tree_nodes {
    static constexpr int MAX_NODES = 16;

    int     n_nodes = 0;
    int32_t tok[MAX_NODES]    = {};
    int     parent[MAX_NODES] = {};
    int     depth[MAX_NODES]  = {};

    bool is_linear() const {
        for (int i = 1; i < n_nodes; ++i) {
            if (parent[i] != i - 1) return false;
        }
        return true;
    }
};

// Merge tokenized branch candidates into a compact prefix-trie rooted at `root_tok`.
// Guarantees topological order (parent[i] < i) and at most min(max_nodes, MAX_NODES) nodes.
inline int g9_grammar_build_trie_from_branches(
        int32_t                                     root_tok,
        const std::vector<std::vector<int32_t>>   & branches,
        int                                         max_nodes,
        g9_grammar_tree_nodes                     & out) {
    out = g9_grammar_tree_nodes();
    const int cap = std::min(max_nodes, g9_grammar_tree_nodes::MAX_NODES);
    if (cap < 2 || branches.size() < 2) return 0;

    out.n_nodes   = 1;
    out.tok[0]    = root_tok;
    out.parent[0] = -1;
    out.depth[0]  = 0;

    // Breadth-first insertion across branch depth ensures every branch gets its first token
    // represented before deeper tokens consume the node budget.
    size_t max_d = 0;
    for (const auto & b : branches) max_d = std::max(max_d, b.size());

    std::vector<int> cur_node(branches.size(), 0);
    for (size_t d = 0; d < max_d && out.n_nodes < cap; ++d) {
        for (size_t bi = 0; bi < branches.size() && out.n_nodes < cap; ++bi) {
            if (cur_node[bi] < 0 || d >= branches[bi].size()) continue;
            const int p = cur_node[bi];
            const int32_t t = branches[bi][d];
            if (t < 0) { cur_node[bi] = -1; continue; }

            // Reuse existing child of `p` with token `t` (prefix sharing).
            int found = -1;
            for (int k = p + 1; k < out.n_nodes; ++k) {
                if (out.parent[k] == p && out.tok[k] == t) {
                    found = k;
                    break;
                }
            }
            if (found >= 0) {
                cur_node[bi] = found;
            } else {
                const int idx    = out.n_nodes++;
                out.tok[idx]     = t;
                out.parent[idx]  = p;
                out.depth[idx]   = out.depth[p] + 1;
                cur_node[bi]     = idx;
            }
        }
    }

    if (out.n_nodes <= 1) {
        out.n_nodes = 0;
        return 0;
    }
    return out.n_nodes;
}

// Extract finite grammar choice branches from `smp` and pack them into a prefix-trie for Token-Tree verify.
// Returns node count (>= 2 on success, 0 if disabled or no finite branch choice applies).
inline int g9_grammar_build_branch_tree(
        const g9::Sampler        & smp,
        int32_t                    root_tok,
        int                        max_nodes,
        int                        max_branches,
        int                        max_len,
        g9_grammar_tree_nodes    & out,
        g9_grammar_stats         * stats = nullptr,
        const g9::GrammarSpecCfg & cfg   = g9::GrammarSpecCfg::cached()) {
    out = g9_grammar_tree_nodes();
    if (!cfg.branch || !smp.constrained()) return 0;

    std::vector<std::vector<int32_t>> branches;
    const int nb = smp.grammar_branch_drafts(branches, max_branches, max_len);
    if (nb < 2) return 0;

    const int nn = g9_grammar_build_trie_from_branches(root_tok, branches, max_nodes, out);
    if (nn >= 2 && stats) {
        ++stats->branch_hits;
        stats->branch_total += nb;
    }
    return nn;
}
