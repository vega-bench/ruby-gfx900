// Qwen3.8 (arch qwen35) forward pass, plain (unfused) decode graph: one token at a time per sequence. Also arch qwen35moe
// (QwenConfig::moe): the same blocks with layer_moe as the FFN.
// Blocks (attention, gated delta net, MLP, MTP) are separate functions so a new release can reuse what matches.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>
#include "../../core/tree_spec.h"

namespace g9 {

// ---- Qwen4-35B-A3B Hybrid-SSM (GDN) + QSA Token-Tree Speculative Verification (Wave 24 Track A) ----
// Pure C++17 host structs & helpers (zero HIP dependency; define G9_Q4_TREE_HEADER_ONLY for host unit tests).

struct Q4TreeEnv {
    bool enabled = false;   // G9_Q4_TREE=0|1 (default 0)
    int width = 0;          // G9_Q4_TREE_W (default 0 = adaptive; otherwise clamped to [2, 16])
    int branch_k = 3;       // G9_Q4_TREE_K (default 3, clamped to [1, 4])

    static Q4TreeEnv parse(const char * e_tree, const char * e_w, const char * e_k) {
        Q4TreeEnv env;
        if (e_tree && *e_tree) env.enabled = std::atoi(e_tree) != 0;
        if (e_w && *e_w) {
            const int w = std::atoi(e_w);
            env.width = w <= 0 ? 0 : std::max(2, std::min(16, w));
        }
        if (e_k && *e_k) {
            env.branch_k = std::max(1, std::min(4, std::atoi(e_k)));
        }
        return env;
    }

    static Q4TreeEnv from_env() {
        return parse(std::getenv("G9_Q4_TREE"), std::getenv("G9_Q4_TREE_W"), std::getenv("G9_Q4_TREE_K"));
    }
};

// Compact POD tree descriptor passed by value to HIP kernels (no extra device allocation).
struct Q4TreeDev {
    int n;
    int8_t parent[16];
    int8_t depth[16];
    int8_t fork_slot[16];
    int8_t reload_slot[16];
    uint16_t anc_mask[16];
};

// Compact POD accepted root-to-node path passed by value to commit/compaction kernels.
struct Q4PathDev {
    int n;
    int8_t idx[16];
};

// Fixed-address device metadata for HIP-graphed Qwen4 verify_tree (allocated lazily on first verify_tree call).
struct Q4TreeMetaDev {
    Q4TreeDev tr;       // n, parent[16], depth[16], fork_slot[16], reload_slot[16], anc_mask[16]
    int pbase;          // committed KV length (n_past_)
    int pos0;           // RoPE base position (n_past_ + pos_off_)
    int pos_off;        // pos_off_
    int conv_half;      // n_past_ & 1 (GDN conv window half)
    int pcp;            // PLE conv history half (pcp_)
    int hcb;            // host KV flushed blocks (kvh_ ? hc_ / P : 0)
    int nb_pre;         // committed QSA blocks (pbase / P)
    int n_forks;        // tree.n_forks (0..4)
};

// DFS-preorder sparse token tree for Qwen4-35B-A3B (N <= 16 nodes, depth <= 15, <= MAX_FORKS live GDN fork states).
// Invariants (enforced by finalize() / valid()):
//   - 1 <= n <= MAX_NODES (16)
//   - parent[0] == -1, 0 <= parent[i] < i for i > 0, no duplicate sibling tokens under same parent
//   - depth[0] == 0, depth[i] == depth[parent[i]] + 1
//   - anc_mask[i] has bit u set iff u is on the path root..i (including self)
//   - DFS preorder: for every t >= 1, ((anc_mask[t - 1] >> parent[t]) & 1u) != 0
//   - LIFO fork-stack plan:
//       * reload_slot[t] >= 0 iff parent[t] != t - 1 (branch switch: reload GDN S + conv_win before step t)
//       * fork_slot[t] >= 0 iff node t has > 1 children (fork point: save GDN S + conv_win after step t)
//       * peak live fork stack depth n_forks <= MAX_FORKS (4); with smallest-subtree-first DFS, every N <= 16 tree has n_forks <= 3.
struct Q4TreeSpec {
    static constexpr int MAX_NODES = 16;
    static constexpr int MAX_FORKS = 4;

    int n = 0;
    int32_t  tokens[MAX_NODES]      = {};
    int32_t  parent[MAX_NODES]      = {};
    int32_t  depth[MAX_NODES]       = {};
    uint16_t anc_mask[MAX_NODES]    = {};
    int8_t   fork_slot[MAX_NODES]   = {};
    int8_t   reload_slot[MAX_NODES] = {};
    int      n_forks = 0;

    void clear() {
        n = 0;
        n_forks = 0;
        std::memset(tokens, 0, sizeof(tokens));
        std::memset(parent, 0, sizeof(parent));
        std::memset(depth, 0, sizeof(depth));
        std::memset(anc_mask, 0, sizeof(anc_mask));
        std::memset(fork_slot, -1, sizeof(fork_slot));
        std::memset(reload_slot, -1, sizeof(reload_slot));
    }

    int init_root(int32_t root_tok) {
        clear();
        tokens[0] = root_tok;
        parent[0] = -1;
        depth[0] = 0;
        anc_mask[0] = 1u;
        fork_slot[0] = -1;
        reload_slot[0] = -1;
        n = 1;
        return 0;
    }

    int find_child(int parent_idx, int32_t tok) const {
        if (parent_idx < 0 || parent_idx >= n) return -1;
        for (int i = parent_idx + 1; i < n; ++i) {
            if (parent[i] == parent_idx && tokens[i] == tok) return i;
        }
        return -1;
    }

    int add_node(int32_t tok, int parent_idx) {
        if (n <= 0 || n >= MAX_NODES) return -1;
        if (parent_idx < 0 || parent_idx >= n) return -1;
        if (tok < 0) return -1;
        if (find_child(parent_idx, tok) >= 0) return -1;
        const int id = n++;
        tokens[id] = tok;
        parent[id] = parent_idx;
        depth[id] = depth[parent_idx] + 1;
        anc_mask[id] = (uint16_t) (anc_mask[parent_idx] | (1u << id));
        fork_slot[id] = -1;
        reload_slot[id] = -1;
        return id;
    }

    // Recompute depth[], anc_mask[], fork_slot[], reload_slot[], n_forks from tokens[]/parent[]/n and validate DFS preorder.
    bool finalize() {
        if (n < 1 || n > MAX_NODES) return false;
        if (parent[0] != -1 || tokens[0] < 0) return false;
        depth[0] = 0;
        anc_mask[0] = 1u;
        int child_count[MAX_NODES] = {};
        for (int i = 1; i < n; ++i) {
            const int p = parent[i];
            if (p < 0 || p >= i || tokens[i] < 0) return false;
            for (int j = p + 1; j < i; ++j) {
                if (parent[j] == p && tokens[j] == tokens[i]) return false;
            }
            depth[i] = depth[p] + 1;
            anc_mask[i] = (uint16_t) (anc_mask[p] | (1u << i));
            // DFS preorder iff parent[i] is an ancestor of i - 1.
            if (((anc_mask[i - 1] >> p) & 1u) == 0u) return false;
            ++child_count[p];
        }
        int rem[MAX_NODES] = {};
        for (int i = 0; i < n; ++i) {
            rem[i] = child_count[i];
            fork_slot[i] = -1;
            reload_slot[i] = -1;
        }
        int stack_node[MAX_FORKS] = {};
        int stack_top = 0;
        int peak = 0;
        for (int t = 0; t < n; ++t) {
            if (t > 0) {
                const int p = parent[t];
                if (p != t - 1) {
                    if (stack_top <= 0 || stack_node[stack_top - 1] != p) return false;
                    reload_slot[t] = (int8_t) (stack_top - 1);
                }
                if (--rem[p] == 0 && child_count[p] > 1) {
                    if (stack_top <= 0 || stack_node[stack_top - 1] != p) return false;
                    --stack_top;
                }
            }
            if (child_count[t] > 1) {
                if (stack_top >= MAX_FORKS) return false;
                fork_slot[t] = (int8_t) stack_top;
                stack_node[stack_top++] = t;
                if (stack_top > peak) peak = stack_top;
            }
        }
        if (stack_top != 0) return false;
        n_forks = peak;
        return true;
    }

    bool valid() const {
        if (n < 1 || n > MAX_NODES || n_forks < 0 || n_forks > MAX_FORKS) return false;
        Q4TreeSpec chk = *this;
        if (!chk.finalize()) return false;
        if (chk.n_forks != n_forks) return false;
        for (int i = 0; i < n; ++i) {
            if (depth[i] != chk.depth[i] || anc_mask[i] != chk.anc_mask[i] ||
                fork_slot[i] != chk.fork_slot[i] || reload_slot[i] != chk.reload_slot[i]) return false;
        }
        return true;
    }

    bool is_linear() const {
        if (!valid() || n_forks != 0) return false;
        for (int i = 1; i < n; ++i) if (parent[i] != i - 1) return false;
        return true;
    }

    int max_depth() const {
        int d = 0;
        for (int i = 0; i < n; ++i) if (depth[i] > d) d = depth[i];
        return d;
    }

    bool attends(int q_node, int kv_node) const {
        if (q_node < 0 || q_node >= n || kv_node < 0 || kv_node >= n) return false;
        return ((anc_mask[q_node] >> kv_node) & 1u) != 0u;
    }

    int ancestor_path(int node, int * out_path) const {
        if (node < 0 || node >= n || !out_path) return 0;
        const int len = depth[node] + 1;
        int cur = node;
        for (int k = len - 1; k >= 0; --k) {
            out_path[k] = cur;
            cur = parent[cur];
        }
        return len;
    }

    bool valid_path(const int * accepted_nodes, int n_acc) const {
        if (!valid() || !accepted_nodes || n_acc < 1 || n_acc > n) return false;
        if (accepted_nodes[0] != 0) return false;
        for (int k = 1; k < n_acc; ++k) {
            const int u = accepted_nodes[k];
            if (u <= accepted_nodes[k - 1] || u >= n) return false;
            if (parent[u] != accepted_nodes[k - 1]) return false;
        }
        return true;
    }

    Q4TreeDev to_dev() const {
        Q4TreeDev d{};
        d.n = n;
        for (int i = 0; i < MAX_NODES; ++i) {
            d.parent[i]      = i < n ? (int8_t) parent[i] : (int8_t) -1;
            d.depth[i]       = i < n ? (int8_t) depth[i] : (int8_t) 0;
            d.fork_slot[i]   = i < n ? fork_slot[i] : (int8_t) -1;
            d.reload_slot[i] = i < n ? reload_slot[i] : (int8_t) -1;
            d.anc_mask[i]    = i < n ? anc_mask[i] : (uint16_t) 0;
        }
        return d;
    }

    static Q4PathDev path_to_dev(const int * accepted_nodes, int n_acc) {
        Q4PathDev p{};
        p.n = n_acc;
        for (int i = 0; i < MAX_NODES; ++i) p.idx[i] = i < n_acc ? (int8_t) accepted_nodes[i] : (int8_t) 0;
        return p;
    }

    static Q4TreeSpec linear(const int32_t * toks, int count) {
        Q4TreeSpec t;
        t.clear();
        if (!toks || count < 1 || count > MAX_NODES) return t;
        t.init_root(toks[0]);
        for (int i = 1; i < count; ++i) t.add_node(toks[i], i - 1);
        t.finalize();
        return t;
    }

    // Convert any valid g9::TokenTree (n <= 16) into a smallest-subtree-first DFS-preorder Q4TreeSpec.
    // Visiting smaller subtrees before the largest child guarantees peak fork stack depth <= 3 (<= MAX_FORKS) for all N <= 16.
    static bool from_token_tree(const TokenTree & src, Q4TreeSpec & out, int * out_to_src = nullptr, int * src_to_out = nullptr) {
        out.clear();
        if (!src.valid() || src.n < 1 || src.n > MAX_NODES) return false;
        const int M = src.n;
        std::vector<int> ch[MAX_NODES];
        int sub_sz[MAX_NODES] = {};
        for (int i = 0; i < M; ++i) sub_sz[i] = 1;
        for (int i = 1; i < M; ++i) ch[src.parent[i]].push_back(i);
        for (int i = M - 1; i >= 1; --i) sub_sz[src.parent[i]] += sub_sz[i];
        for (int i = 0; i < M; ++i) {
            std::sort(ch[i].begin(), ch[i].end(), [&](int a, int b) {
                if (sub_sz[a] != sub_sz[b]) return sub_sz[a] < sub_sz[b];
                if (src.prob[a] != src.prob[b]) return src.prob[a] > src.prob[b];
                return a < b;
            });
        }
        int map_s2o[MAX_NODES];
        std::fill(map_s2o, map_s2o + MAX_NODES, -1);
        std::function<void(int, int)> dfs = [&](int u, int p_out) {
            const int id = out.n++;
            map_s2o[u] = id;
            if (out_to_src) out_to_src[id] = u;
            out.tokens[id] = src.tok[u];
            out.parent[id] = p_out;
            for (int v : ch[u]) dfs(v, id);
        };
        dfs(0, -1);
        if (src_to_out) {
            for (int i = 0; i < M; ++i) src_to_out[i] = map_s2o[i];
        }
        return out.finalize();
    }

    static Q4TreeSpec from_token_tree_clamped(const TokenTree & src, int max_nodes = MAX_NODES) {
        Q4TreeSpec out;
        if (!src.valid()) return out;
        const int lim = std::max(1, std::min(max_nodes, MAX_NODES));
        TokenTree trimmed = src.n > lim ? select_optimal_subtree(src, lim) : src;
        (void) from_token_tree(trimmed, out);
        return out;
    }

    TokenTree to_token_tree() const {
        TokenTree t;
        t.clear();
        if (!valid()) return t;
        t.add_root(tokens[0]);
        for (int i = 1; i < n; ++i) t.add_child(parent[i], tokens[i], 0.5f, TokenTree::SRC_NEURAL);
        return t;
    }

    // Build a 2-branch hybrid tree: Branch A (e.g. MTP) + Branch B (e.g. Lookup / RepoIndex), sharing any matching prefix.
    static Q4TreeSpec build_hybrid(int32_t root_tok,
                                   const int32_t * branch_a, int len_a,
                                   const int32_t * branch_b, int len_b,
                                   int max_nodes = MAX_NODES) {
        const int lim = std::max(1, std::min(max_nodes, MAX_NODES));
        TokenTree tt;
        tt.add_root(root_tok);
        int cur = 0;
        if (branch_a && len_a > 0) {
            for (int i = 0; i < len_a && tt.n < lim; ++i) {
                if (branch_a[i] < 0) break;
                const int nid = tt.add_child(cur, branch_a[i], 0.85f, TokenTree::SRC_NEURAL);
                if (nid < 0) break;
                cur = nid;
            }
        }
        if (branch_b && len_b > 0) {
            (void) merge_hybrid_branch(tt, branch_b, len_b, lim, 0.85f);
        }
        return from_token_tree_clamped(tt, lim);
    }

    // Build an optimal DFS-preorder tree from DFlash-2 top-K [P][K] ids & probabilities.
    static Q4TreeSpec from_dflash_topk(int32_t root_tok,
                                       const int32_t * ids, const float * probs,
                                       int P, int K,
                                       int max_nodes = MAX_NODES,
                                       float min_prob = 0.0f) {
        const int lim = std::max(1, std::min(max_nodes, MAX_NODES));
        std::vector<std::vector<TreeCand>> pos_cands;
        if (ids && probs && P > 0 && K > 0) {
            pos_cands.resize((size_t) P);
            for (int r = 0; r < P; ++r) {
                pos_cands[r].reserve((size_t) K);
                for (int k = 0; k < K; ++k) {
                    pos_cands[r].push_back({ids[(size_t) r * K + k], probs[(size_t) r * K + k]});
                }
            }
        }
        TokenTree tt = build_optimal_tree(root_tok, pos_cands, lim, min_prob);
        return from_token_tree_clamped(tt, lim);
    }
};

// Softmax over per-position DFlash-2 top-TOP logits and extract top-K [P][K] candidate ids & probabilities.
inline void q4_dfl_topk_probs(const int32_t * top_ids, const float * top_vals, int P, int TOP, int K,
                              int32_t * out_ids, float * out_probs) {
    if (!top_ids || !top_vals || !out_ids || !out_probs || P <= 0 || TOP <= 0 || K <= 0) return;
    const int k_use = std::min(K, TOP);
    for (int r = 0; r < P; ++r) {
        const int32_t * rid = top_ids + (size_t) r * TOP;
        const float * rval = top_vals + (size_t) r * TOP;
        float mx = rval[0];
        for (int c = 1; c < TOP; ++c) if (rval[c] > mx) mx = rval[c];
        double tot = 0.0;
        for (int c = 0; c < TOP; ++c) tot += std::exp((double) rval[c] - (double) mx);
        const double inv = tot > 0.0 ? 1.0 / tot : 0.0;
        for (int k = 0; k < k_use; ++k) {
            out_ids[(size_t) r * K + k] = rid[k];
            out_probs[(size_t) r * K + k] = (float) (std::exp((double) rval[k] - (double) mx) * inv);
        }
        for (int k = k_use; k < K; ++k) {
            out_ids[(size_t) r * K + k] = -1;
            out_probs[(size_t) r * K + k] = 0.0f;
        }
    }
}

} // namespace g9

#ifndef G9_Q4_TREE_HEADER_ONLY
#include <atomic>
#include <thread>
#include <memory>
#include <initializer_list>
#include <string>
#include <utility>
#include <set>
#include <map>
#include "config.h"
#include "gguf_file.h"
#include "model.h"
#include "ckpt.h"
#include "exp_cache.h"
#include "mv_gfx900.h"
#include "dgraph.h"
#include "kv_rotor.h"
#include "../qwen4-35b-a3b/qwen4_vram_plan.h"

namespace g9 {

// Drop-in DevBuf subclass supporting non-owning aliases (phase-aliased scratch arena & mapped host ip_).
// Implicitly converts to DevBuf* / const DevBuf* so graph27.inc, qwen4_graph.inc, and reg_ require zero changes.
struct Q4Buf : DevBuf {
    bool aliased = false;
    Q4Buf() = default;
    ~Q4Buf() { release(); }
    Q4Buf(const Q4Buf &) = delete;
    Q4Buf & operator=(const Q4Buf &) = delete;
    Q4Buf(Q4Buf && o) noexcept : DevBuf(), aliased(o.aliased) {
        p = o.p; n = o.n;
        o.p = nullptr; o.n = 0; o.aliased = false;
    }
    Q4Buf & operator=(Q4Buf && o) noexcept {
        if (this != &o) {
            release();
            p = o.p; n = o.n; aliased = o.aliased;
            o.p = nullptr; o.n = 0; o.aliased = false;
        }
        return *this;
    }
    void alloc(size_t bytes) {
        if (aliased) { p = nullptr; n = 0; aliased = false; }
        DevBuf::alloc(bytes);
    }
    void alias(uint8_t * base, size_t off, size_t bytes) {
        release();
        aliased = true;
        p = bytes ? (void *) (base + off) : nullptr;
        n = bytes;
    }
    void release() {
        if (aliased) { p = nullptr; n = 0; aliased = false; }
        else DevBuf::release();
    }
};

namespace clef { struct Record; }
class DFlash2;
struct DflState;

struct QwenOptions {
    int n_ctx = 4096;
    bool load_mtp = true;
    std::string mtp_path;   // a GGUF holding blk.<n_layer> (nextn), for files without one
    std::string dflash_path;   // Qwen4 on one card or the row split: a DFlash2 drafter GGUF (dflash2.h)
    bool kv_q8 = false;     // q8_0 KV cache (272-byte rows; G9_KV=q8_0 also turns it on)
    bool kv_host = false;   // qwen4exp: K / V in pinned host RAM, a VRAM cache of the selected blocks (G9_KV_HOST=1 also)
    int prefill_chunk = 1024;  // batched GEMM prefill: tokens a chunk, halved until it fits in memory (0: off; G9_PCHUNK sets it exactly)
    int n_slots = 1;        // independent sequences, each with its own KV cache, GDN / conv state and MTP h (use_slot)
    const class Qwen35 * share = nullptr;   // another Qwen35 of the same file on the same card: its weights, no second copy
    bool reader = false;    // with share: prefills slots lent to it (lend); no KV cache or host rows of its own
    std::string ple_path;   // qwen4exp: the GGUF holding per_layer_token_embd (default: G9_PLE, else the model's split siblings)
};

class Gemm;

bool qwen35_is_mat(const TensorInfo & t, bool qwen4);   // the tensors Qwen35 uploads as matrices (Weights::load is_mat)
struct TsGroup;
struct TsComm;

// a pass's values on the device, for the kernels of a decode graph (qwen4_graph.inc)
struct Q4Step {
    int seq, seq2, seq3;    // TsComm's counters of this card as the pass starts
    int gen, m9, kstep;     // rs_gen_, Mv9Buf::seq, kstep_
    int past, row, pos, poff;   // the pass's first KV row, the same in the ring, its RoPE position, pos_off_
    int conv, pcp;          // the halves in use of the GDN conv windows and of the PLE conv history
    int hcb;                // host KV: blocks below are in host RAM
};
// per-column values on the device for Qwen4 decode_batch HIP graphs (qwen4_graph.inc, qwen4_batch.inc)
struct Q4BStep {
    int past[8];            // each column's slot n_past (KV row to write; dense n_kv = past + 1)
    int row[8];             // KV ring row to write (sel ? past % qsa_W_ : past)
    int pos[8];             // RoPE position (past + pos_off)
    int poff[8];            // pos_off (for k_idx_pool_bg)
    int conv[8];            // GDN conv half (past & 1)
    int pcp[8];             // PLE conv history half (st_pcp)
    int hcb[8];             // host KV flushed block count (hc_ / P)
    int j0[8];              // completing pool block index ((past + 1) / P > past / P ? past / P : -1)
};
template <int Q4Step::*N> struct QInt;   // an argument that counts from field N (qwen35.hip)
struct Q4Graphs;
struct Q4GraphsDel { void operator()(Q4Graphs * p) const; };

class Qwen35 {
public:
    static double table_ms();   // Qwen4: host time spent in the n-gram table so far (all instances)
    Qwen35(const GGUFFile & f, const QwenConfig & c, const QwenOptions & o);
    ~Qwen35();

    const QwenConfig & cfg() const { return c_; }
    int n_vocab() const { return c_.n_vocab; }
    int n_ctx() const { return o_.n_ctx; }
    int n_past() const { return n_past_; }
    // RoPE position of KV row i is i + pos_off() for text. An image of n embedding rows on an nx x ny grid advances
    // the position by max(nx, ny), not n (llama.cpp mtmd M-RoPE), so pos_off() <= 0 after images. Per slot.
    int pos_off() const { return pos_off_; }
    void set_pos_off(int o);

    // Captures normalized rows in order. Scoped to one model and one request.
    void clef_rows(const clef::Record & record, float * device_rows);
    void reset();                                   // empty sequence: zero GDN/conv state, KV length 0 (the current slot)
    // slots (QwenOptions::n_slots): every call below works on the current slot's sequence. Switching is O(1) (the
    // state buffers swap) and stream-ordered; not between a forward_n and its commit.
    int n_slots() const { return (int) park_.size(); }
    int slot() const { return slot_; }
    void use_slot(int s);
    // one decode step for B (1..BMAX) different slots: token toks[b] of slot slots[b]. The matvecs run B columns at
    // once; the GDN and attention steps run per column on that slot's state. Returns device logits, row b for slot
    // slots[b]. Per column the arithmetic is decode()'s (the multi-column matvecs are bit-identical per column).
    static constexpr int BMAX = 8;
    const float * decode_batch(const int * slots, const int32_t * toks, int B);
    // two groups of slots in flight (layer split: the far card runs one group's next step while the home card finishes
    // the other's). begin queues group g's step (g 0 / 1; B 1..BMAX slots, decode() for B = 1, else decode_batch()) and
    // its top K (1..64, B K <= 512) into g's own logits and host buffers; end waits for it: ids / vals [B][K], returns
    // its logits rows (valid until g's next begin). The same arithmetic as decode_batch() a column. Nothing else may run
    // on the model between a begin and its end except the other group's begin / end.
    void decode_batch_begin(int g, const int * slots, const int32_t * toks, int B, int K);
    const float * decode_batch_end(int g, int32_t * ids, float * vals);
    // one decode step; token >= 0 looks up the embedding, else embd (n_embd floats, host) is the input row.
    // pos4: M-RoPE (t, h, w, e) position; nullptr = text (all four = n_past). Returns device logits.
    const float * decode(int token, const float * embd = nullptr, const int * pos4 = nullptr);
    void logits_to_host(float * out) const;         // n_vocab floats, synchronous
    void row_to_host(const float * row, float * out) const;   // a logits row of decode / forward_n / mtp (n_vocab floats), synchronous
    // the K (1..64) largest logits, ids and values, largest first (equal values: lower id first), synchronous
    void topk_to_host(int K, int32_t * ids, float * vals);
    hipStream_t stream() const { return st_; }
    // layer split over 2 to G9_MAX_CARDS cards (G9_SPLIT=d0,d1,..,home[:c1,c2,..]): layers [0, c1) on card d0, [c1, c2) on d1, .., the
    // rest and the head on card home. c1; 0: one card
    int split() const { return cuts_.empty() ? 0 : cuts_[0]; }
    // tensor split (G9_TSPLIT=a,b[,..]; tsplit.inc): this object is card a's part and drives the other cards'
    bool tsplit() const { return ts_ != nullptr; }
    bool rsplit() const { return rs_; }

    // ---- multi-token forward (MTP verify, chunked prefill) and the MTP head (ruby)
    // tokens a forward_n (MTP draft depth <= 4, DFlash2 7 drafts, lookup runs up to NMAX - 1). Past CMAX columns the
    // matvecs run as launches of at most CMAX columns each (mvq8n; mv.hip's kernels are written for <= 8): each column's
    // sums are those of one column, so a forward_n of any width still matches decode() bit for bit
    static constexpr int NMAX = 24;
    static constexpr int CMAX = 8;
    static constexpr int VMAX = NMAX;               // columns a verify_batch (up to NMAX across active slots); the saved GDN rows hold this many
    // feed n (1..NMAX) tokens at positions n_past .. n_past + n - 1 WITHOUT committing the recurrent state: logits
    // of every token (logits_n(i), device), the output-normed hidden of every token (h_n(i), device); KV rows are
    // written for all n. Per token the arithmetic is decode()'s, so the logits match decode() bit for bit.
    void forward_n(const int32_t * toks, int n);
    void commit(int a);                             // keep the first a tokens of the last forward_n (GDN / conv, n_past)
    // ---- Qwen4-35B-A3B Hybrid-SSM (GDN) + QSA sparse Token-Tree Speculative Verification (Wave 24 Track A)
    // Verify a DFS-preorder sparse token tree (N <= 16, <= 4 live forks) WITHOUT committing recurrent state.
    // Outputs logits_n(i) and h_n(i) for every node i = 0..tree.n-1, bit-identical to sequential decode() along every path.
    // Supports both 1-card and G9_RSPLIT=0,1. Default (G9_Q4_TREE=0) allocates zero extra VRAM.
    void verify_tree(const Q4TreeSpec & tree);
    // Commit accepted root-to-node path accepted_nodes[0..n_acc-1] (accepted_nodes[0] == 0): compacts KV (VRAM/host-KV,
    // f16/q8_0/rotor4) + indexer raw keys, rebuilds closed QSA pools, commits PLE/GDN/DFlash along path, advances n_past_.
    void commit_tree(const Q4TreeSpec & tree, const int * accepted_nodes, int n_acc);
    static Q4TreeEnv tree_env() { return Q4TreeEnv::from_env(); }
    bool tree_enabled() const { return c_.qwen4 && Q4TreeEnv::from_env().enabled; }
    int64_t tree_graph_replays() const;
    int64_t dfl_graph_replays() const;
    const float * logits_n(int i) const { return logits_.as<float>() + (size_t) i * c_.n_vocab; }
    const float * h_n(int i) const { return hbuf_.as<float>() + (size_t) i * h_width(); }
    int h_width() const { return c_.qwen4 ? c_.hcw() : c_.n_embd; }   // floats an MTP h row (qwen4exp: the hc-wide residual)
    bool has_mtp() const { return mtp_on_; }
    std::vector<StateRegion> state_regions();       // recurrent state + the pending MTP h (CheckpointStore)
    // chat resume (g9-server): the current slot's per-row buffers for rows [0, n), each a prefix of its buffer: K and V of
    // every attention layer (the MTP head's too) and, qwen4, the indexer's raw keys and the pooled keys of complete
    // blocks. Empty when they are not plain prefixes on one card: host KV, or a layer or tensor split.
    std::vector<StateRegion> seq_regions(int n);
    // chat resume: rows [0, n) were just restored through seq_regions(n) and are text (RoPE position = row). A slot that
    // has read an image takes the position of a pool's first row from its table: those of the pools that begin in the
    // restored rows are the slot's previous conversation's until they are written again here.
    void seq_restored(int n);
    void prepare_checkpoint();
    void restore_checkpoint_prefix(const int32_t * tokens, int n);
    void set_n_past(int n);   // host KV: rows past n come from the ring again
    void bench_depth(int n);                        // bench only: n zero KV rows before the prompt (attention cost of depth n)   // after restoring a checkpoint taken at n tokens
    // the MTP head on n (1..NMAX) pairs (h rows on the device, n_embd apart; tokens) at MTP positions pos0 ..
    // pos0 + n - 1 (its own KV cache). Leaves the last pair's shared-head-normed hidden in mtp_h(); returns the
    // last pair's device logits (nullptr unless want_logits).
    const float * mtp(const float * h, const int32_t * toks, int n, int pos0, bool want_logits, const float * embd = nullptr);   // embd (host): input rows instead of toks
    const float * mtp_h() const { return mtph_.as<float>(); }
    // ---- the DFlash2 drafter (Qwen4, one card; dflash2.h): its context rows follow every commit by themselves
    bool has_dflash() const { return dfl_ != nullptr; }
    bool dfl_ready(int s);                 // slot s has context rows up to its n_past
    // 7 drafts and the drafter's confidence in each ([Z][7]) after the last token of each of Z (1..4) slots (not yet fed to
    // the model); nv > 0: only ids below nv. Synchronous. Like mtp(): not between a forward_n and its commit
    void dfl_draft(const int * slots, const int32_t * last, int Z, int32_t * out, float * conf, int nv);
    // Multi-branch DFlash-2 tree extraction (zero extra draft passes): runs dfl_top() once for `slot` after `last`,
    // softmaxes each of the P=7 positions' TOP=16 logits, and writes top-K [P][K] token ids & probabilities.
    void dfl_draft_tree(int slot, int32_t last, int K, int32_t * out_ids, float * out_probs, int nv = 0);
    hipEvent_t prof_lm = nullptr;                   // G9_MTP_PROF (g9-gen): recorded before the lm_head of forward_n / mtp
    int mtp_vocab = 0;                              // > 0: the draft lm_head scores only ids 0 .. mtp_vocab - 1 (BPE merge order)
    int mtp_nlog() const { return mtp_nlog_; }      // logits the last mtp() call wrote (n_vocab, or the reduced count)
    const float * draft_head(const DevMat & Wo, const float * x);   // the MTP lm_head (reduced vocab: mtp_vocab)
    float * hpend() { return hpend_.as<float>(); }  // a device row for the caller's pending h (zeroed by reset)
    float * hcat() { return hcat_.as<float>(); }    // NMAX device rows for the caller to assemble pairs in
    // the K largest of each of nrows device rows (stride floats apart), nrows * K <= 512; ids / vals [row][K]
    void topk_rows(const float * src, int64_t stride, int nrows, int K, int32_t * ids, float * vals, int nv = 0);   // nv: logits a row (0: n_vocab)
    // the logits ids[0 .. n) of the same rows, [row][n], in host memory: penalties (G9_PEN_MTP) need the window's tokens beside the top
    // K, not whole rows. Queued: read them after the next topk_rows (it waits for the stream, of both cards on a row split)
    // and before the next gather_rows. ids must be ones the row holds (an MTP row: below mtp_nlog()). null: not possible (no ids,
    // more than GATHER, more than NMAX rows, no pinned memory); take the whole rows (row_to_host)
    static constexpr int GATHER = 2048;
    const float * gather_rows(const float * src, int64_t stride, int nrows, const int32_t * ids, int n);

    // ---- batched prefill (ruby): n tokens at n_past .. n_past + n - 1, committed, in chunks of pchunk() tokens
    // (GEMM matmuls). mtp_pairs: also run the MTP head over the (h_{j-1}, x_j) pairs (its KV cache) and leave the
    // last h in hpend(). all_logits (host, n x n_vocab floats, optional): every token's logits. Returns the last
    // token's device logits.
    int pchunk() const { return pm_; }
    // g9-server's slots: prefill() calls yield_fn while it runs, so the other slots' decode steps go in between and the
    // prefill's chunks (its arithmetic) stay as they are. yield_fn(false): before a chunk (not the first); any call is
    // allowed, another slot's prefill too. yield_fn(true): between two layers of a chunk, only when yield_want() is true
    // (one card, no image rows): decode / decode_batch / forward_n + commit / mtp of at most NMAX pairs on other slots,
    // no prefill. It must leave this prefill's slot current. Not called with a tensor split; a row split calls only
    // yield_fn(false) (both cards wait at the chunk boundary meanwhile).
    std::function<void(bool)> yield_fn;
    std::function<bool()> yield_want;
    std::function<void()> chunk_done;      // prefill(): after each chunk, n_past() moved on
    // a row / tensor split (G9_SPLIT_CANCEL, default 1), where yield_fn is not called: at a chunk's start (not the first) rank
    // 0 asks split_stop() (cheap, no side effects). true: once rank 1 waits at the same start (every earlier chunk queued on
    // both cards), split_edge() runs on this thread; it may save a checkpoint (both cards' state is still) and what it
    // throws stops the prefill on both ranks, n_past() the chunks done. Not called for the first chunk. On a tensor split an
    // image's chunks ask too (prefill_embd): a stop there leaves part of its rows, pos_off() not moved, nothing to resume from.
    std::function<bool()> split_stop;
    std::function<void()> split_edge;
    const float * h_dec(int b) const { return (c_.qwen4 ? hbuf_ : xn_).as<float>() + (size_t) b * h_width(); }   // after decode / decode_batch, before any other call: column b's MTP h row
    const float * h_pipe(int g, int b) const { return gh_[g].as<float>() + (size_t) b * h_width(); }   // the same for group g's last step, until its next begin
    int rows_to_flush() const;             // host KV: tokens until commit / decode copies ring rows to the host (INT_MAX without)
    // ---- a second instance that reads prompts while this one decodes (one card; the reader: QwenOptions share + reader).
    // lend: slot s's state (not the current slot) moves into r, whose calls then work on it; take_back returns it. Both
    // streams must be idle for it. Until take_back nothing here may touch slot s.
    void lend(int s, Qwen35 & r);
    void take_back(int s, Qwen35 & r);
    size_t reader_bytes() const { return scratch_b_ + ((size_t) 128 << 20); }   // what a reader allocates (measured, Qwen4 after full chunks: 1.25 GB, scratch_b_ 1.1 to 1.2)
    void set_cus(int n);                   // the stream runs on the card's first n CUs (0: all); waits for the old stream
    bool card_shared = false;              // another stream runs kernels: no kernel that needs all its blocks resident at once
    // ---- elastic expert cache (Qwen4, G9_EXP_ELASTIC=1; else both do nothing and return 0). shrink: moves the coldest experts
    // to GTT until at least bytes_needed of HBM2 came free on the card (row split: on each card); reclaim: brings the hottest
    // ones back within bytes_available. Both return the bytes a card, wait for the stream and leave the decode graphs valid.
    // Between steps, on the thread that runs the model. 0 too while the reader runs (card_shared) or inside a fanned-out call.
    // reset(), prefill() and the decode steps call them by themselves to keep G9_EXP_ELASTIC_MIN_FREE_MB free. Room a caller
    // shrank for must be in use before the next reset(): what is still free then goes back to the experts.
    size_t exp_cache_shrink(size_t bytes_needed);
    size_t exp_cache_reclaim(size_t bytes_available);
    // MTP verify for S slots in one pass (qwen4, one card or row split): C tokens a slot (toks [S][C]), or variable n[i]
    // tokens for slot slots[i] (sum(n) <= NMAX). Column off + i is slots[g]'s token i: logits_n() / h_n() of it are
    // forward_n's. Then one commit_col a slot (a of its tokens), in any order, before any other step.
    bool can_verify_batch(int S, int C) const;
    bool can_verify_batch_n(int total, int max_c) const;
    void verify_batch(const int * slots, int S, const int32_t * toks, int C);
    void verify_batch(const int * slots, const int * n, const int32_t * toks, int ns);
    void commit_col(int s, int col, int a);
    void drop_n();                         // after an error between forward_n and commit: forget the forward_n, on all ranks
    const float * prefill(const int32_t * toks, int n, bool mtp_pairs, float * all_logits = nullptr);
    // an image: n = nx * ny embedding rows (host, n_embd floats each, row-major over the grid) at KV rows n_past ..
    // n_past + n - 1, M-RoPE positions (p, p + row, p + col, 0) with p = n_past + pos_off; then pos_off += max(nx, ny)
    // - n. mtp_pairs: the MTP head gets the image rows as its embedding input. Committed. Returns the last row's
    // device logits.
    const float * prefill_embd(const float * embd, int nx, int ny, bool mtp_pairs);

private:
    // ---- tensor split. ts_ (rank 0 only) holds the other rank; comm_ is set on both
    struct TsRankArg { TsComm * comm; int rank, dev; bool rs; };
    Qwen35(const GGUFFile & f, const QwenConfig & c, const QwenOptions & o, const TsRankArg * peer_of);
    std::unique_ptr<TsGroup> ts_;
    TsGroup * ts_home_ = nullptr;          // a rank past 0: rank 0's group (its worker threads run their calls; pf_yield)
    Qwen35 * ts_root_ = nullptr;           // a rank past 0: rank 0's engine (mid-chunk pf_yield decision atomic)
    bool pf_hand_ = false;                 // split: the running fanned prefill meets rank 0's yield_fn (pf_yield)
    int pf_mid_t_ = 0;                     // split mid-chunk pf_yield step counter
    std::atomic<int> pf_mid_dec_{0};       // rank 0 -> peer mid-chunk pf_yield decision ((t << 2) | act, INT_MAX on abort)
    TsComm * comm_ = nullptr;
    int ts_rank_ = 0, ts_dev_ = 0;
    bool ts_lm_ = false;                   // G9_TS_LM: output.weight sharded across G9_TSPLIT ranks (v_loc_ rows/rank)
    int64_t v_loc_ = 0, v_off_ = 0;        // this rank's output.weight row count and vocab offset (full n_vocab / 0 when !ts_lm_)
    void ts_lm_head(const float * x, float * out, int nt);
    const float * ts_draft_head(const float * x);
    std::shared_ptr<struct PartProf> parts_;   // G9_PARTS=1 (measurement only): where a Qwen4 pass's time goes, both cards of a row split too
    void part(int kind, bool end = false);
    DevBuf q4_pf_arena_;                   // G9_Q4_SCRATCH_ALIAS=1: 256B-aligned phase-aliased scratch arena (must outlive all Q4Buf members)
    bool q4_scratch_alias_ = false;
    Q4ScratchPlan q4_scratch_plan_{};
    Q4Buf rsj_;                            // row split: both cards' head outputs, joined
    DevBuf rsg_;                           // qwen4_rsgdn.inc (G9_RS_GDN_P4): k_rsg_head's counters and step outputs
    void rsg_alloc();                      // at load: rsg_ (none unless G9_RS_GDN_P4 and the row split with 16 heads a card)
    bool rsg_head(int il, float * zp);     // layer_gdn's head as k_rsg_head (64 blocks); false: k_gdn_head
    void out_gdn(int il, int nt);          // ssm_out on the GDN heads' q8_1 output (q8b_) -> t_
    void out_gdn_f(int il, int nt);        // the same from fp32 (gn_)
    bool rs_out_i8(const std::string & name, const float * x, int kd, int nt, float * out = nullptr);   // out null: t_
    void ffn_dense_rs(int il, int nt, const char * gate, const char * up, const char * down, float * out);   // rsplit27.inc
    const float * rs_draft_head(const float * x);
    void out_attn(int il, int nt);         // attn_output on ao_ -> t_
    bool rs_kcut(const DevMat & W, int64_t k_mine) const;   // G9_RS_KO: W cut by columns (K = this card's heads' half)
    void rs_ksum(int nt);                  // G9_RS_KO: t_ (nt x n_embd) += the other card's partial (hc_own_: of this card's columns only)
    bool hc_own_ = false;                  // q4_body: a card keeps its own columns of the residual and of t_ only (G9_HC_OWN, qwen4_host.inc)
    bool rs_ = false;                      // row split (G9_RSPLIT; qwen4_rsplit.inc): block outputs are whole on both cards
    DevBuf rs_bar_;                        // its kernels' grid barrier counter, and the next arrival round
    unsigned rs_gen_ = 0;
    int coop_dev_ = 0;                     // device for cooperative grid-barrier occupancy checks (single-card / stage home)
    void q4_coop_warmup();                 // pre-warm cooperative occupancy cache at load (avoids HIP queries in graph capture)
    bool q4_moe_rs(int il, int nt);
    // decode graphs (qwen4_graph.inc)
    std::unique_ptr<Q4Graphs, Q4GraphsDel> q4g_;
    bool q4g_begin(int mode, int n, int row);
    bool q4g_begin_batch(const int * slots, int B);
    bool q4g_begin_tree(const Q4TreeSpec & tree, int row);
    void q4g_end();
    template <class F> void q4g_run(F f);
    bool q4g_on() const;                                         // between q4g_begin and q4g_end of a pass with a graph form
    template <int Q4Step::*N> QInt<N> q4g_v(int off = 0, int plain = 0) const;   // the pass's value N + off, from the device; outside a graph's pass: plain
    QInt<&Q4Step::gen> q4g_gen(unsigned g) const;                // the host's value as it is, or as an offset from the pass's
    QInt<&Q4Step::kstep> q4g_kstep() const;
    QInt<&Q4Step::hcb> q4g_hcb() const;
    int q4g_nch() const;
    int q4g_nblk() const;
    bool g27_begin(int mode, int n, int row);                    // G9_27B_GRAPH (graph27.inc): q4g_begin for Qwen3.8-27B (mode 0 decode, 1 forward_n)
    int q4g_ch() const;                                          // graph27.inc: the pass's key chunk size
    // row split: the lm head's rows are cut too; each card has its half of every logits row, at its place in the row
    // the head's rows are dealt out in runs of RS_RUN (so the draft's first mtp_vocab ids are halved too): rank r's j-th logit is
    // id rs_id(r, j); in a logits row it sits at r V / 2 + j
public:
    static constexpr int RS_RUN = 256;
private:
    static int rs_id(int r, int j) { return j / RS_RUN * (2 * RS_RUN) + r * RS_RUN + j % RS_RUN; }
    static void rs_merge(const float * va, const float * vb, int nrows, int K, int32_t * ids, float * vals);
    void dfl_top(const int * slots, const int32_t * last, int Z, int nv);   // dfl_draft up to the blocks' top-K tables in dtk_
    void rs_lm(const float * x, float * out, int nt, int64_t ids = 0);   // ids: only the first ids of them
    void rs_row(bool mtp, int64_t off, float * out) const;     // this card's half of a row -> its places in out
    bool q4_attn_cols(int il, int nt, int pbase, bool r8);     // forward_n's dense attention, all columns in one launch
    bool ts_fan() const;                   // a public call to run on both ranks
    template <class F> auto ts_run(F f);   // f(rank r) on rank r's worker thread, f(*this) here
    void ts_sum(float * x, size_t n);      // the ranks' partial block outputs, added (no-op without tensor split)
    const float * ts_h(const float * h, size_t n);   // the MTP head's input: rank 0's rows, on every rank
    void rs_mtp_tag(const float * h);                // qwen4_rsmtph.inc (G9_RS_MTP_H): rank 0 tags h's engine buffer before a fanned mtp()
    const float * rs_mtp_hin(const float * h, size_t n);   // q4_mtp's h: this rank's own copy when tagged, else ts_h
    DevBuf ts_hin_;

    std::unique_ptr<DFlash2> dfl_;
    std::unique_ptr<DflState> dst_;        // the current slot's drafter context
    DevBuf dtap_, dlog_;                   // the last pass's tap rows; draft logits
    float * dtk_ = nullptr;                // pinned: top-16 of the 7 draft rows of 4 blocks
    std::vector<float> dmask_;
    void dfl_init(const DFlash2 * share);
    void dfl_tap(int il, int nt);
    void dfl_feed(int row, int n, int pos);   // tap rows row .. of the last pass: the current slot's tokens at pos ..
    void dfl_feed_tree(const int * accepted_nodes, int n_acc, int pos);   // compact dtap_ along winning path and feed drafter

    void pf_yield(bool in_chunk);          // prefill(): yield_fn, with the chunk's live rows set aside
    void pf_split_edge();                  // pf_yield(false) on a split: G9_SPLIT_CANCEL's chunk-start handshake
    DevBuf yb_[5];                         // the rows the other slots' steps use meanwhile
    void layer_gdn(int il);
    void layer_gdn_n(int il, int nt, const int * seg_slots = nullptr, const int * seg_lens = nullptr, int nseg = 0);   // seg_slots: verify_batch per-slot segments
    void layer_gdn_pf(int il, int nt);             // prefill: the chunk's tokens, state committed
    void layer_attn(int il, const int pos4[4], int nt, int pbase);
    void layer_ffn(int il, int nt = 1);
    // SwiGLU on xn_ (nt rows) into out: the dense FFN (ffn_gate / up / down) or qwen35moe's shared expert (*_shexp)
    void ffn_dense(int il, int nt, const char * gate, const char * up, const char * down, float * out);
    void layer_moe(int il, int nt);                // qwen35moe FFN into t_: routed experts + the gated shared expert
    void layer_gdn_b(int il, const int * slots, int B);                     // decode_batch: per-slot GDN state
    void layer_attn_b(int il, const int * slots, int B);                    // decode_batch: per-slot KV cache
    std::vector<DevBuf> & st_kv(int s, bool v) { return s == slot_ ? (v ? kv_v_ : kv_k_) : (v ? park_[s].kv_v : park_[s].kv_k); }
    std::vector<DevBuf> & st_ssm(int s) { return s == slot_ ? ssm_ : park_[s].ssm; }
    std::vector<DevBuf> & st_conv(int s) { return s == slot_ ? conv_ : park_[s].conv; }
    int & st_np(int s) { return s == slot_ ? n_past_ : park_[s].n_past; }
    int & st_po(int s) { return s == slot_ ? pos_off_ : park_[s].pos_off; }
    DevBuf & st_pconv(int s) { return s == slot_ ? pconv_ : park_[s].pconv; }
    int & st_pcp(int s) { return s == slot_ ? pcp_ : park_[s].pcp; }
    std::vector<DevBuf> & st_ik(int s) { return s == slot_ ? ik_ : park_[s].ik; }
    std::vector<Q4Buf> & st_ip(int s) { return s == slot_ ? ip_ : park_[s].ip; }
    std::vector<DevBuf> & st_kmap(int s) { return s == slot_ ? kmap_ : park_[s].kmap; }
    int & st_hc(int s) { return s == slot_ ? hc_ : park_[s].hc; }
    DevBuf & st_pool_pos(int s) { return s == slot_ ? q4_pool_pos_ : park_[s].pool_pos; }
    int mv_cols_ = NMAX;                   // matvec (not GEMM) up to this many columns (decode_batch: BMAX)
    void mv(const std::string & name, const float * x, int64_t K, float * out, int nt = 1);   // quantise x (if needed) + matvec
    // several matrices on the same x; a prefill chunk runs them as one GEMM (G9_GEMM_NOFUSE=1: separately)
    void mvm(std::initializer_list<std::pair<std::string, float *>> mo, const float * x, int64_t K, int nt);
    void mvq(const DevMat & W, float * out);
    int mv_split(const std::string & name, const float * x, int64_t K, float * out);   // split-K partials; returns their count
    // mv_q8 of nt (1..NMAX) columns in launches of at most CMAX (as even as possible: 12 -> 6 + 6, 16 -> 8 + 8); y: nt rows of
    // ys q8_1 blocks, out: os floats apart (ks > 1: split-K partials ps floats apart, as mv_q8)
    void mvq8n(const DevMat & W, const void * y, int64_t ys, float * out, int64_t os, int nt, int ks = 1, int64_t ps = 0);
    void norm_q8(const float * add, const float * w, int nt = 1);                              // x += add; xn = rms(x) * w (+ q8)                                       // matvec on the current q8 buffer

    const DevMat & M(const std::string & n) const;     // trunk weights, else the drafter file's
    const float * Vv(const std::string & n) const;

    const GGUFFile & f_;
    std::unique_ptr<GGUFFile> mf_;         // drafter file (QwenOptions::mtp_path)
    Weights mw_;
    QwenConfig c_;
    QwenOptions o_;
    Weights w_;
    const TensorInfo * emb_ = nullptr;
    float * clef_dst_ = nullptr;
    int clef_left_ = 0;
    void clef_append(int n);
    hipStream_t st_ = nullptr;
    int n_past_ = 0;
    int pos_off_ = 0;                      // RoPE position - KV row (images)
    const int * img_pos_ = nullptr;        // device, 4 ints a token: per-token M-RoPE positions of the current chunk (prefill_embd)
    DevBuf posb_;                          // img_pos_ storage
    void set_img_pos(const void * host, size_t bytes);   // upload a chunk's positions (every stage's card on a layer split)

    // per layer state
    std::vector<DevBuf> kv_k_, kv_v_;      // f16 / q8_0 / rotor4 [n_ctx][n_head_kv][kv_rb_], attention layers
    std::vector<DevBuf> kv_kf_, kv_vf_;    // G9_KV=rotor4: fp16 sink + recent ring window per attention layer
    std::vector<DevBuf> ssm_, conv_;       // fp32 [v_heads][128][128], [conv_dim][kernel-1], recurrent layers
    // scratch
    DevBuf xres_[2];                       // residual stream, ping-pong (the fused add+norm writes the other one; skipped on qwen4)
    int cur_ = 0;
    DevBuf xn_, q8_, t_, beta_, alpha_, co_, g_, b_, go_, logits_, scores_;
    Q4Buf qkv_, z_, gn_, qg_, kk_, vv_, q_, gate_, ao_, fg_, fu_, fh_;
    std::vector<float> hrow_;
    // decode_batch_begin / _end: per group its logits rows, pinned top-K (512 values, 512 ids) and input rows, its event
    DevBuf glog_[2], gh_[2];               // gh_: its MTP h rows
    float * gtk_[2] = {nullptr, nullptr}, * gin_[2] = {nullptr, nullptr};
    hipEvent_t gev_[2] = {nullptr, nullptr};
    int gB_[2] = {0, 0}, gK_[2] = {0, 0}, gq_ = -1;   // gq_: the group being queued (its input rows go through gin_)
    const float * up_rows(const float * rows, int n);   // rows for an upload: gin_[gq_] (pinned) while a group is queued
    void topk_enqueue(const float * src, int64_t stride, int nrows, int K, float * host, int nv = 0);
    // the MTP head's input rows (host) into mtpe_: more than NMAX (a prefill chunk's pairs) through two pinned buffers,
    // each reused once its last upload is done. A pageable copy of MBs holds the host until the stream gets there, and on
    // a layer split the far card would wait for its next chunk meanwhile.
    void mtp_upload(const float * rows, int n);
    float * mpin_[2] = {nullptr, nullptr};
    hipEvent_t mpev_[2] = {nullptr, nullptr};
    int mpi_ = 0;
    DevBuf q8b_;                           // a second q8_1 buffer (fused kernels write it while q8_ is still read)
    DevBuf tkv_, tki_;                     // top-K: per-block candidates (topk_to_host)
    float * tk_mapped_ = nullptr;          // device alias of tk_host_ for small synchronous results
    float * tk_host_ = nullptr;            // pinned: K values then K ids
    float * ga_host_ = nullptr;            // gather_rows (pinned, made at its first call): GATHER ids, then NMAX rows of values
    Q4Buf attn_part_;                      // split-K attention partials (k_attn_split; sub-aliased with qpart_ in phase arena)
    bool attn_old_ = false;                // G9_ATTN_OLD=1: the one-block-a-head kernel
    bool kvq8_ = false;                    // q8_0 KV rows (QwenOptions::kv_q8)
    bool kv_rotor_ = false;                // G9_KV=rotor4: rotated 4-bit KV rows + fp16 window (kv_rotor.h)
    KvRotorParams kvr_p_{};
    int kvr_seed(int il) const { return il + (comm_ ? ts_rank_ * c_.n_head_kv : 0); }
    KvRotorCache kvr_cache(int il, int s = -1) const;
    int64_t kv_rb_ = 0;                    // bytes a (position, kv head) KV row
    Q4Buf gpf_;   // GDN prefill scratch
    DevBuf hbuf_, gsv_, qkvs_, cl_, mtpe_, cat_, mtph_, mtplog_, hpend_, hcat_;   // forward_n / commit / MTP
    int mtp_nlog_ = 0;
    size_t gsv_per_ = 0, qkvs_per_ = 0;
    int64_t qst_ = 0;                      // floats between forward_n's saved qkv rows (k_gdn_commit); 0: conv_dim
    int n_recr_ = 0, last_n_ = 0;
    bool mtp_on_ = false;
    bool fuse_ = true;                     // fused small-op kernels (G9_NO_FUSE=1: the separate kernels, for A/B)
    const float * q8_src_ = nullptr;       // what q8_ currently holds (to reuse a quantisation)
    int pm_ = 0;                           // prefill chunk (0: no GEMM prefill)
    int pf_min_ = 26;                      // prefill() below this many tokens: forward_n chunks (G9_PF_MIN)
    std::unique_ptr<Gemm> gemm_;
    // qwen35moe scratch: router logits [NB][n_expert]; ids [NB][K], weights [NB][K], shared gate [NB] (msel_); expert rows
    // (decode / forward_n: the (token, slot) pairs z = t K + k; a prefill chunk: rows grouped by expert, padded to 8):
    // q8_1 input (myq_), gate / up out, h (q8_1), down out; the shared expert's out; the row tables (prefill)
    Q4Buf mlog_, msel_, myq_, mg_, mu_, mhq_, mdn_, msh_, mrow_;
    std::vector<int> mids_h_, mrow_h_;
    int mrows_max_ = 0, mnb_ = 0;
    bool moe_check_ = false;               // G9_MOE_CHECK=1 (debug): grouped expert matvecs vs one mv_q8 an expert, first decode step
    std::set<int> moe_checked_;            // the layers G9_MOE_CHECK has checked
    struct SlotState {                     // a parked slot's sequence state (the current slot's lives in the members)
        std::vector<DevBuf> kv_k, kv_v, kv_kf, kv_vf, ssm, conv;
        DevBuf hpend, cl;
        std::vector<DevBuf> stage_cl, stage_pool;   // layer split: the other stages' commit tables; every stage's pool_pos
        int n_past = 0, pos_off = 0;
        // qwen4: the PLE conv history (+ its half) and token history, the QSA indexer cache, the image pool positions
        DevBuf pconv, pool_pos;
        int pcp = 0;
        std::vector<int32_t> ptok;
        std::vector<DevBuf> ik;
        std::vector<Q4Buf> ip;
        // qwen4 host KV: the pinned host rows and their device views, the VRAM block cache tables, rows already on the host
        std::vector<uint8_t *> hk, hv, hik, hkd, hvd, hip;
        std::vector<DevBuf> kmap, krev, kstamp;
        int hc = 0;
        std::unique_ptr<DflState> dst;
        SlotState(); SlotState(SlotState &&) noexcept; ~SlotState();   // DflState is complete in qwen35.hip only
    };
    std::vector<SlotState> park_;          // n_slots entries; park_[slot_] is empty while slot_ is current
    int slot_ = 0;
    void swap_state(SlotState & S);        // the current sequence's state <-> S
    size_t scratch_b_ = 0;
    std::vector<std::pair<int, hipStream_t>> cu_st_;   // set_cus: a stream a CU count
    int cus_ = 0;
    int build_commit_table(const std::vector<DevBuf> & ssm, const std::vector<DevBuf> & conv, DevBuf & cl, int lo = 0, int hi = 1 << 30);
    int nr_home_ = 0;                      // recurrent layers in cl_ (all of them on one card)

    // ---- layer split over N = 2 .. G9_MAX_CARDS stages. One object drives all of them: stage s runs layers [cuts_[s - 1], cuts_[s]) (from
    // 0, to n_layer) on its card; the last stage, home, also has the head and the MTP block. Every scratch buffer in reg_ has a copy a
    // stage: the members are the active stage's set (with the stream and the GEMM), Stage holds the others', go_to() exchanges them.
    // Weights and per-layer state live on the card that runs the layer. Home is active between calls, so stream() and every device
    // pointer the callers read are home's. The residual crosses through pinned host memory (no peer copies).
    // Two stages may be on one card (G9_ALLOW_DUP_DEVS=1, testing): each still has its own stream and buffers.
    struct Stage {
        int dev = -1, lo = 0, hi = 0;      // its card and layers
        Weights w;                         // its layers' weights (home's are w_); this and the next five: empty while it is active
        hipStream_t st = nullptr;
        std::unique_ptr<Gemm> gemm;
        std::vector<DevBuf> reg;           // its copies of reg_
        DevBuf pool_pos;                   // .. of q4_pool_pos_
        Mv9Buf m9;
        int nr = 0;                        // recurrent layers in its commit table (stage_cl_)
        float * xfer = nullptr;            // pinned: the residual rows on their way to the next stage
        hipEvent_t ev_out = nullptr, ev_in = nullptr;   // they are in xfer (this card's event) / read from it (the next card's)
    };
    std::vector<std::unique_ptr<Stage>> stages_;   // empty: no layer split
    std::vector<int> cuts_;
    int stage_ = 0, home_ = 0;             // the active stage; the last one
    // != 0: a layer split, and the layer where the residual leaves the active stage: `split_ && il == split_` in a pass over the layers is
    // a hop. On home, which no hop leaves, the last cut: il < split_ is another stage's layer
    int split_ = 0, dev_home_ = -1;
    bool far_ = false;                     // the active stage is not home
    Weights wf_;                           // the active stage's weights when it is not home, else empty
    std::vector<DevBuf *> reg_;
    std::vector<DevBuf> stage_cl_;         // the current slot's commit tables of the stages before home (home's: cl_)
    int stage_of(int il) const { int s = 0; while (s < home_ && il >= cuts_[s]) ++s; return s; }
    int owner(int il) const { return split_ ? stages_[stage_of(il)]->dev : dev_home_; }
    hipStream_t stage_st(int s) const { return s == stage_ ? st_ : stages_[s]->st; }
    void go_to(int s);
    void go_far() { if (split_) go_to(0); }        // the first layers' stage (the PLE layer's too)
    void go_home() { if (split_) go_to(home_); }
    void swap_side() { go_to(far_ ? home_ : 0); }  // between the first stage and home (qwen4_qsa.inc, qwen4_vision.inc: `side`)
    template <class F> void each_stage(F f) {      // f() with every stage active in turn, the active one first; it is active again after
        const int at = stage_;
        f();
        for (int s = 0; s < (int) stages_.size(); ++s) if (s != at) { go_to(s); f(); }
        if (split_) go_to(at);
    }
    hipStream_t far_st() const { return stage_st(0); }
    hipStream_t lst(int il) const { return split_ ? stage_st(stage_of(il)) : st_; }   // layer il's card's stream
    void sync_both() { G9_CK(hipStreamSynchronize(st_)); for (auto & s : stages_) if (s->st) G9_CK(hipStreamSynchronize(s->st)); }   // every stage's
    void hop(DevBuf & b, size_t bytes);    // b's first bytes to the next stage's b, which becomes the active one
    void hop_x(const float * pend, int nt); // qwen35: add the pending FFN output, hop xres_
    void mid_pool_positions(int nt);       // qwen4 images, in a stage between the first and home: this pass's rows in its q4_pool_pos_
    void mid_kvh_reset();                  // host KV: kvh_reset() for the scratch of those stages
    void zero_state(std::vector<DevBuf> & v);   // per-layer buffers on their cards (stream-ordered on one card)

    // ---- qwen4exp (QwenConfig::qwen4): qwen4.inc (kernels), qwen4_host.inc (these). DRAFT: one slot, dense QSA (phase 1)
    const float * q4_decode(int token, const float * embd, const int * pos4);
    // decode_batch for qwen4: the trunk on B columns (hc mixers, MoE, matvecs batched); per column on its slot's state:
    // the PLE conv / history, the GDN head, the attention (dense or QSA) and the indexer cache (q4_gdn_b, q4_attn_b)
    const float * q4_decode_batch(const int * slots, const int32_t * toks, int B);
    void q4_gdn_b(int il, const int * slots, int B);
    int vc_ = 1;                           // decode_batch's columns a slot (verify_batch: C, the slot repeated)
    int vc_last_ = 0;
    int vseg_n_ = 0;                       // > 0: verify_batch pass with variable per-slot column counts
    int vseg_slot_[BMAX] = {};
    int vseg_col_[BMAX] = {};
    int vseg_len_[BMAX] = {};
    int vcol_off_[NMAX] = {};              // offset of column b within its slot (0 .. vseg_len_[g] - 1)
    std::vector<int32_t> vtoks_;
    std::map<std::pair<int, int>, DevBuf> vcl_;   // (slot, first column): its k_gdn_commit table
    void q4_attn_b(int il, const int * slots, int B);
    bool q4_attn_dense_b(int il, const int * slots, int B);
    void q4_attn_col(int il, int col);                           // column col's attention on the current slot (decode()'s launches)
    std::vector<int64_t> ple_bat_;                               // decode_batch: per column its n-gram window (ngram - 1 history + the token)
    int ple_B_ = 0;                                              // > 0: ple_gather reads ple_bat_ (B columns), else ple_all_
    void q4_forward_n(const int32_t * toks, int n);
    void q4_verify_tree(const Q4TreeSpec & tree);
    void q4_verify_tree_g(const Q4TreeSpec & tree);
    void q4_tree_meta_upload(const Q4TreeSpec & tree, int pbase);
    void layer_gdn_tree(int il, const Q4TreeSpec & tree);
    void layer_attn_tree(int il, const int pos4[4], int pbase, const Q4TreeSpec & tree);
    bool q4_attn_tree_qsa(int il, const int pos4[4], int pbase, const Q4TreeSpec & tree);
    void ple_prep_tree(const Q4TreeSpec & tree);
    void ple_commit_tree(const Q4TreeSpec & tree, const int * accepted_nodes, int n_acc);
    void q4_compact_kv_tree(int pos0, const int * accepted_nodes, int n_acc);
    const Q4TreeSpec * tree_active_ = nullptr;   // non-null only while q4_verify_tree runs q4_body
    Q4TreeSpec last_tree_{};
    bool last_tree_valid_ = false;
    DevBuf gdn_tree_fork_s_, gdn_tree_fork_c_;   // lazy transient per-layer GDN fork stack (~2-8 MiB total, 0 when unused)
    DevBuf d_tree_meta_;                         // lazy fixed-address device Q4TreeMetaDev (0 bytes when G9_Q4_TREE=0)
    Q4TreeMetaDev * tree_meta_h_ = nullptr;      // lazy 4-slot pinned host ring for async H2D before graph replay
    int tree_meta_i_ = 0;
    int64_t tree_graph_replays_ = 0;
    const float * q4_prefill(const int32_t * toks, int n, bool mtp_pairs, float * all_logits);
    const float * q4_mtp(const float * h, const int32_t * toks, int n, int pos0, bool want_logits, const float * embd);
    void q4_embed(const float * rows, int nt);                   // host embedding rows -> hres_ (hc copies)
    void q4_body(int nt, const int pos4[4], int pbase, int mode, bool lm = false); // the trunk on hres_ (mode 0 decode, 1 forward_n, 2 prefill; lm: the logits too):
                                                                 // h -> hbuf_, the final mixer's output -> xn_
    bool hcp_on(int nt);                                         // qwen4_hcpf.inc: a prefill chunk's mixers split by tokens over the two cards
    void q4_body_pf(int nt, const int pos4[4], int pbase);       // q4_body's mode 2 with them
    // mixer p ("blk.N.hc_attn_", "output_hc_", ..) on R -> xn_ (+ q8_), hinj_; bo (not null): first R += bo x 2 sigmoid(hinj_)
    // (the previous block's combine, fused into the mixer's norm on the decode path)
    void hc_pre(const std::string & p, float * R, int nt, bool inject, const float * bo = nullptr);
    float * q4_stage(int which, int n);   // pinned host rows (which 0: embedding, 1: PLE) for n <= pin_cap_ tokens, else null
    float * pin_ = nullptr;               // 2 pin_cap_ E floats; the last upload from it is pin_ev_ (waited before a refill)
    hipEvent_t pin_ev_ = nullptr;
    int pin_cap_ = 0;
    void hc_post(int nt);                                        // hres_ += t_ x 2 sigmoid(hinj_)
    float * q4_inj();                                            // the hinj_ half with the latest inject
    int hcc_ = 1;                                                // hc mixer columns a block (decode_batch sets it; G9_HC_C)
    int hinj_p_ = 0;                                             // hinj_ ping-pong (fused mixer: reads one half, writes the other)
    bool q4_moe(int il, int nt);                                 // the fused decode MoE (qwen4_host.inc); false: not applicable
    float * q4_qkvz(int il);                                     // GDN decode qkv + z in one matvec; returns z (null: not applicable)
    const DevMat * q4_qkvz_mat(int il);                          // its checks + tune entry: the merged qkv+z matrix, or null
    void ple_prep(const int32_t * toks, int n);                  // host: the n-gram windows (ple_all_); ple_apply gathers
    void ple_gather();                                           // host: hash + gather of ple_all_ -> pemb_ (overlaps layer 0)
    struct PleAhead { std::thread t; std::atomic<int> at{0}; std::atomic<bool> stop{false}; std::vector<int64_t> all; ~PleAhead() { stop = true; if (t.joinable()) t.join(); } };
    bool ple_ahead(const int32_t * toks, int n, PleAhead & a);   // prefill: a host thread asks for the pages of the whole prompt's rows; false: off
    const PleAhead * pla_ = nullptr;                             // the running prefill call's (calls nest: a prompt read between two chunks of another)
    int pla_need_ = 0;                                           // the pending chunk's end in it: ple_gather waits for that
    std::vector<int64_t> ple_all_;                               // ngram - 1 history tokens + the ple_n_ pending ones
    int ple_n_ = 0;
    void ple_apply(int nt, const int * slots = nullptr);         // pemb_ -> hres_ (gate, dilated causal conv); slots: decode_batch columns
    void ple_in(int nt);                                         // its first part: the rows gathered, uploaded and multiplied
    void ple_commit(const int32_t * toks, int a, int col = 0);   // conv history + token history after a committed tokens (pn_ from column col)
    const float * q4_prefill_image(const float * embd, int nx, int ny, bool mtp_pairs);
    void q4_record_pool_positions(int pbase, int nt);
    DevBuf q4_pool_pos_;   // position of each QSA pool’s first KV row; allocated on first image
    void qsa_index(int il, int nt, int pbase, bool defer);       // indexer cache: raw + pooled keys (phase 2 groundwork)
    std::unique_ptr<GGUFFile> pf_;                               // the file holding per_layer_token_embd (null: the model file)
    const TensorInfo * pemb_t_ = nullptr;
    DevBuf hres_, hinj_;                                         // hc residual [NB][hc E]; inject (2 halves, q4_inj)
    Q4Buf hxn_, hli_, hlo2_, hgate_;                             // hc mixer scratch (phase 0 in q4_pf_arena_)
    Q4Buf pemb_, pkey_, pval_, pg_;                              // PLE phase 1 scratch (layer 0 only)
    DevBuf pn_, pconv_;                                          // PLE conv input (live until ple_commit); conv history (2 halves)
    int pcp_ = 0;                                                // the current pconv_ half
    std::vector<int32_t> ptok_;                                  // the last ngram - 1 committed tokens, oldest first (-1: none)
    std::vector<int32_t> fwd_toks_;                              // the last forward_n's tokens (commit feeds the PLE history)
    std::vector<float> prow_;                                    // host n-gram rows
    std::vector<DevBuf> ik_;                                     // per attention layer: raw [n_ctx][DI] indexer keys (f16)
    std::vector<Q4Buf> ip_;                                      // per attention layer: pooled [n_ctx / P] indexer keys (VRAM or mapped host RAM)
    Q4Buf kidx_;
    // Direct BF16 router weights (G9_Q4_ROUTER_BF16=1): lossless load-time packed uint4 buffer, skips 80 MiB FP32 upload & lazy RouterB16
    std::vector<DevBuf> q4_rb16_arenas_;
    std::vector<const uint4 *> q4_rb16_;
    std::set<std::string> q4_rb16_skip_;
    const uint4 * q4_rb16(int il) const { return il >= 0 && il < (int) q4_rb16_.size() ? q4_rb16_[il] : nullptr; }
    void q4_load_router_bf16(const GGUFFile & f, int nl_total, int lo, int hi, bool include_mtp, int fixed_dev);
    bool idx_on_ = false;                                        // G9_QSA_IDX=1: fill the indexer cache (unused until phase 2)
    bool qsa_dense_ = false;                                     // G9_QSA_DENSE=1: dense past the exact range (not upstream's math)
    // QSA selection past the dense-exact range and the host-RAM KV cache (qwen4_qsa.inc)
    bool q4_attn(int il, const int pos4[4], int nt, int pbase, bool r8);  // false for a fully dense pass
    void qsa_init(const QwenOptions & o, size_t NB);
    void qsa_free();
    void qsa_attn_q(int il, int qt0, int a, int n, bool r8 = false, int pbase = 0, bool use_recent = false);
    void qsa_bench_depth(int n);
    bool kvh_get(int il, int a, int n);
    void kvh_reset();
    size_t kvh_alloc(int n_ctx);           // host rows + cache tables of one slot into hk_ .. kstamp_; returns host bytes
    size_t qsa_ip_alloc_host(int n_ctx, std::vector<uint8_t *> & hip_vec, std::vector<Q4Buf> & ip_vec);
    void kvh_swap(SlotState & S);
    void kvh_flush();
    void kvh_rewind(int n);
    static bool qsa_kv_host_env();
    static bool qsa_ip_q8_env();
    static int qsa_half(const QwenOptions & o);
    static int qsa_slots();
    static int qsa_group();
    int qsa_read_group() const;
public:
    static size_t qsa_kv_rows(const QwenConfig & c, const QwenOptions & o);   // rows of an attention layer's K / V buffers
    bool kv_host() const { return kvh_; }
    bool kv_rotor() const { return kv_rotor_; }
    bool qsa_ip_q8() const { return qsa_ip_q8_; }
    bool qsa_ip_host() const { return qsa_ip_host_; }
private:
    bool qsa_on_ = false;                                        // selection past the dense-exact range (n_ctx > top_k + P - 1; G9_QSA=0: off)
    bool kvh_ = false;                                           // host KV (G9_KV_HOST=1, QwenOptions::kv_host)
    bool qsa_ip_q8_ = false;                                     // G9_QSA_IP_Q8=1: symmetric int8 pooled indexer keys (136 B/block)
    bool qsa_ip_host_ = false;                                   // G9_QSA_IP_HOST=1|auto: pooled indexer keys in zero-copy mapped pinned host RAM
    int qsa_kb_ = 0, qsa_H_ = 0, qsa_W_ = 0, qsa_S_ = 0;         // blocks picked; host KV ring half / ring rows (n_ctx without host KV) / cache slots
    int64_t qsa_ldsc_ = 0;
    int qsa_ldsel_ = 0;
    Q4Buf qir_, qiq_, qsc_, qsel_, qpart_;                       // indexer q (raw, normed + rotated), scores, lists, attention partials
    std::vector<uint8_t *> hk_, hv_, hik_, hkd_, hvd_, hip_;     // host KV: pinned K / V / raw indexer / pooled indexer rows (n_ctx), device views
    std::vector<DevBuf> kmap_, krev_, kstamp_;                   // host KV per layer: block -> slot, slot -> block, slot's last step
    DevBuf kneed_, kst_, kmiss_;
    int * kflag_ = nullptr;                                      // pinned copy of kst_
    int kstep_ = 0, hc_ = 0;                                     // host KV: step counter; rows [0, hc_) are in host RAM
    // gfx900 (mv_gfx900.hip; empty on other targets)
    Mv9Buf m9_;                                                  // scratch (layer split: the active stage's)
    ExpCache exp_cache_;                                         // optional HBM2 + GTT MoE expert cache (G9_EXP_CACHE_*)
    void exp_cache_step(int n_tokens);
    struct ExpPeers { std::vector<ExpCache *> ec; std::vector<hipStream_t> st; };
    ExpPeers exp_peers() const;                                  // row split: ranks 1 .. n - 1's caches and streams
    bool exp_elastic_ok() const;                                 // the experts may move now, and this is the rank that says so
    size_t exp_elastic_keep() const;                             // HBM2 to keep free now
    void exp_elastic_fit(size_t keep, bool grow);                // under `keep` free: shrink; grow: else reclaim what was shed
    size_t exp_shed_ = 0;                                        // bytes a card that shrinks took and no reclaim brought back
    int exp_tick_ = 0;                                           // decoded tokens since the last look at the free memory
    bool exp_pf_ = false;                                        // a GEMM prefill ran: its buffers exist
    bool exp_said_ = false;
    bool lm9_ = false;                                           // the lm head's rows are in lm9_pack's layout (row split)
    int m9_att_ = 0;                                             // the attention layer's matvecs already done: 1 q k v and the indexer's k, 2 its q
    void lm9_load(const Qwen35 * share);
    void attn_mv9(int il, int nt, int pbase);                    // an attention layer's matvecs on xn_ in one launch
    bool ple_mv9(const DevMat & key, const DevMat & val, int nt);   // ple_key and ple_value on pemb_ in one launch; false: not here
};

} // namespace g9
#endif // G9_Q4_TREE_HEADER_ONLY
