// Wave 24 Track B + Wave 26 Track F: Drop-in server integration helpers for Grammar Jump-Forward,
// Grammar-Filtered Speculative Drafting (linear + token-tree), Finite Grammar Branch Token-Tree Injection,
// Paged-KV CoW prefix reuse selection, and Prometheus metrics formatting.
//
// Pure C++17 host-testable when G9_GRAMMAR_SPEC_HOST_ONLY is defined (omits libllama-backed text.h).
#pragma once

#include "grammar_spec.h"
#ifndef G9_GRAMMAR_SPEC_HOST_ONLY
#include "text.h"
#endif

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

// Pre-check whether the active grammar has a deterministic forced span of >= min_len tokens
// BEFORE running an expensive drafter (e.g. DFlash-2, MTP, HBM2 burst).
// When >= min_len forced tokens are available, writes them into `drafts[0..nf-1]` and returns nf
// so the caller can jump straight to verify_n without burning a drafter pass. Returns 0 otherwise.
template <class SamplerLike>
inline int g9_grammar_try_jump(
        const SamplerLike        & smp,
        int32_t                  * drafts,
        int                        max_drafts,
        int                        min_len = 2,
        g9_grammar_stats         * stats   = nullptr,
        const g9::GrammarSpecCfg & cfg     = g9::GrammarSpecCfg::cached()) {
    const int need = std::max(1, min_len);
    if (!cfg.jump || !smp.constrained() || !drafts || max_drafts < need) return 0;

    const int cap = std::min(max_drafts, cfg.jump_max);
    if (cap < need) return 0;

    std::vector<int32_t> forced;
    if (!smp.grammar_forced_draft(forced, cap) || static_cast<int>(forced.size()) < need) return 0;

    const int nf = std::min(cap, static_cast<int>(forced.size()));
    for (int i = 0; i < nf; ++i) drafts[i] = forced[static_cast<size_t>(i)];
    if (stats) {
        ++stats->cycles;
        ++stats->jump_hits;
        stats->jump_tokens += nf;
    }
    return nf;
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
template <class SamplerLike>
inline int g9_grammar_augment_drafts(
        const SamplerLike        & smp,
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

// Filter any flat topological token tree (n_nodes <= 16, node 0 = pending root, 0 <= parent[i] < i)
// against the active grammar stepper (G9_GRAMMAR_FILTER=1).
// Sets keep_out[0] = true and keep_out[i] = true iff every token along root..i is grammar-valid.
// Returns the number of trimmed draft nodes (0 if disabled / unconstrained / all valid).
template <class SamplerLike, class ParentInt>
inline int g9_grammar_filter_tree_mask(
        const SamplerLike        & smp,
        int                        n_nodes,
        const int32_t            * toks,
        const ParentInt          * parent,
        bool                     * keep_out,
        g9_grammar_stats         * stats = nullptr,
        const g9::GrammarSpecCfg & cfg   = g9::GrammarSpecCfg::cached()) {
    if (!keep_out || n_nodes <= 0) return 0;
    const int N = std::min(n_nodes, 16);
    for (int i = 0; i < N; ++i) keep_out[i] = true;
    if (!cfg.filter || !smp.constrained() || N <= 1 || !toks || !parent) return 0;

    bool has_child[16] = {};
    for (int i = 1; i < N; ++i) {
        const int p = static_cast<int>(parent[i]);
        if (p >= 0 && p < i) has_child[p] = true;
    }

    // Walk every leaf path once so shared prefixes are validated in a single grammar_filter_draft call.
    int8_t state[16] = {};   // 0 unknown, 1 valid, -1 invalid
    state[0] = 1;
    int32_t path_toks[16] = {};
    int     path_nodes[16] = {};
    for (int leaf = 1; leaf < N; ++leaf) {
        if (has_child[leaf]) continue;
        int d = 0;
        for (int u = leaf; u > 0 && d < 16; u = static_cast<int>(parent[u])) {
            path_nodes[d] = u;
            path_toks[d]  = toks[u];
            ++d;
        }
        std::reverse(path_nodes, path_nodes + d);
        std::reverse(path_toks, path_toks + d);
        const int valid = smp.grammar_filter_draft(path_toks, d);
        for (int k = 0; k < d; ++k) {
            const int u = path_nodes[k];
            if (k < valid) {
                if (state[u] == 0) state[u] = 1;
            } else {
                state[u] = -1;
            }
        }
    }

    int kept_drafts = 0;
    keep_out[0] = true;
    for (int i = 1; i < N; ++i) {
        const int p = static_cast<int>(parent[i]);
        keep_out[i] = (p >= 0 && p < i && keep_out[p] && state[i] == 1);
        if (keep_out[i]) ++kept_drafts;
    }
    const int trimmed = (N - 1) - kept_drafts;
    if (stats) {
        ++stats->cycles;
        ++stats->filter_calls;
        stats->filter_trimmed += trimmed;
    }
    return trimmed;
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
template <class SamplerLike>
inline int g9_grammar_build_branch_tree(
        const SamplerLike        & smp,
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

// ---- Wave 26 Track F: Pure-C++17 Paged-KV CoW prefix reuse selector (host-testable) ----
// Decides whether an incoming prompt on slot `self` should:
//   - LiveFork: zero-copy CoW fork from another live slot (`paged_fork_slot` + optional rewind to `tokens`),
//   - CkptMatch: zero-copy CoW page attachment (`paged_match_prefix`) backed by a page-aligned SWA checkpoint,
//   - None: fall through to local slot reuse / prefill.
struct g9_paged_reuse_slot {
    bool   ok         = false;
    bool   same_owner = true;
    size_t common     = 0;       // longest token prefix shared with incoming prompt (<= N - 1)
    size_t min_rewind = 0;       // shortest live SWA-safe rewind point of this slot
    size_t aligned_ck = 0;       // longest page-aligned checkpoint length <= common in this slot's CheckpointStore
};

enum class g9_paged_reuse_kind { none = 0, live_fork = 1, ckpt_match = 2 };

struct g9_paged_reuse_plan {
    g9_paged_reuse_kind kind   = g9_paged_reuse_kind::none;
    int                 donor  = -1;
    size_t              tokens = 0;
};

inline g9_paged_reuse_plan g9_paged_kv_pick_reuse(
        int                                      self,
        size_t                                   have_local,
        size_t                                   min_tokens,
        size_t                                   page_size,
        bool                                     require_owner,
        const std::vector<g9_paged_reuse_slot> & slots) {
    g9_paged_reuse_plan best;
    const size_t floor_tok = std::max(have_local + 1, std::max<size_t>(1, min_tokens));
    for (int s = 0; s < static_cast<int>(slots.size()); ++s) {
        const auto & sv = slots[static_cast<size_t>(s)];
        if (!sv.ok) continue;
        if (s != self && require_owner && !sv.same_owner) continue;

        // Option A: O(1) zero-copy CoW live fork from another slot whose SWA ring still covers `common`.
        if (s != self && sv.common >= floor_tok && sv.common >= sv.min_rewind) {
            if (sv.common > best.tokens ||
                (sv.common == best.tokens && best.kind != g9_paged_reuse_kind::live_fork)) {
                best.kind   = g9_paged_reuse_kind::live_fork;
                best.donor  = s;
                best.tokens = sv.common;
            }
        }

        // Option B: page-aligned SWA checkpoint backed by committed/LRU pages in KvBlockArena (self or donor).
        if (sv.aligned_ck >= floor_tok && page_size > 0 && (sv.aligned_ck % page_size) == 0) {
            if (sv.aligned_ck > best.tokens) {
                best.kind   = g9_paged_reuse_kind::ckpt_match;
                best.donor  = s;
                best.tokens = sv.aligned_ck;
            }
        }
    }
    return best;
}

// ---- Wave 26 Track F: Prometheus /metrics formatter for speculation & paged-KV counters ----
inline void g9_append_wave26_metrics(
        std::string & out,
        uint64_t      grammar_jump_tokens,
        uint64_t      grammar_filter_trimmed,
        uint64_t      tree_verify_cycles,
        uint64_t      tree_alt_recoveries,
        uint64_t      paged_kv_prefix_tokens) {
    auto put = [&out](const char * name, const char * help, uint64_t v) {
        char b[384];
        std::snprintf(b, sizeof b,
                      "# HELP %s %s\n# TYPE %s counter\n%s %llu\n",
                      name, help, name, name, static_cast<unsigned long long>(v));
        out += b;
    };
    put("ruby_grammar_jump_tokens_total",
        "Forced-span draft tokens injected by G9_GRAMMAR_JUMP.",
        grammar_jump_tokens);
    put("ruby_grammar_filter_trimmed_total",
        "Grammar-disallowed draft tokens stripped by G9_GRAMMAR_FILTER before GPU verify.",
        grammar_filter_trimmed);
    put("ruby_tree_verify_cycles_total",
        "Token-tree speculative verification cycles executed.",
        tree_verify_cycles);
    put("ruby_tree_alt_recoveries_total",
        "Token-tree verification cycles recovered via an alternate/off-spine branch.",
        tree_alt_recoveries);
    put("ruby_paged_kv_prefix_tokens_total",
        "Prompt prefix tokens reused via G9_GL_KV_PAGED CoW prefix sharing.",
        paged_kv_prefix_tokens);
}
