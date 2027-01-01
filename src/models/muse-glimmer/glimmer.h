// Muse Glimmer 1.5 (arch "muse-glimmer") forward pass on one card or a tensor split over two (G9_TSPLIT=a,b) or four
// (G9_TSPLIT=a,b,c,d) cards.
// The arithmetic is llama.cpp's src/models/muse-glimmer.cpp (the KLD reference); GlimmerConfig (config.h) has the block.
//
// Passes: decode (1 token), forward_n (1 .. NMAX tokens, not committed: speculative verify), prefill (chunks of
// prefill_chunk tokens through the int8 / fp16 GEMMs, committed). decode and forward_n run the same q8_1 matvecs and
// the same attention kernel, so a forward_n column's logits are decode()'s bit for bit (g9-gen --check-n).
//
// KV cache, f16 [row][n_head_kv][128]: a global (NoPE) layer keeps every position (row = position); the sliding-window
// layers a ring of W = n_swa - 1 + max(prefill_chunk, NMAX) rows, position p in row p % W (nothing is ever moved). The ring
// holds the last W positions a pass wrote (swa_base(): the oldest of them), committed or not, so a rewind (set_n_past) is
// possible down to min_rewind(): W - n_swa + 1 tokens (the prefill chunk) below the furthest position once it has wrapped.
// Further back: state_regions() / set_restored(), a copy of the rings taken at that length (g9-server's checkpoints).
//
// G9_GL_KV=q8_0 | f16-q8_0 | rotor4 (GlimmerOptions::kv_type; f16): the global layers' rows, the only ones that grow with n_ctx, in kv_rotor.h's
// low-bit formats: 136 / 72 bytes a row of 128 dims, not 256 (f16-q8_0 keeps K in fp16 and V in rotated q8_0). The sliding-window rings stay f16. Each slot also has an fp16 window of these
// layers, the first 8 tokens and a ring of the latest 96: a token reads its last 64 keys and the first 8 from there, the ones between from
// the low-bit rows. decode() and forward_n() (k_gl_attn_lb: k_gl_attn_v2 on such rows) still give the same bits, also in decode_batch
// and by graph. The ring's slack is a rolled back forward_n; a longer rewind takes the window back from the copy made when the last prompt
// was read (the same bits), or makes its rows from the low-bit ones where that copy does not reach (close, not the same bits).
//
// Slots (GlimmerOptions::n_slots, 1 .. 8): as many sequences, each with its own KV rows, rings and length. set_slot picks the one every
// call works on (slot 0 at the start: with one slot nothing changes); decode_batch gives several slots a token each in one
// pass, the weights read once, each slot's logits decode()'s bit for bit. verify_batch is that pass with several columns a slot
// (BMAX = 16 in all): a forward_n of each slot's own width at once, commit_batch then keeps each slot's own number of them.
//
// Decode graphs (glimmer_graph.inc, G9_GL_GRAPH, default 1; G9_GRAPH=0 turns every engine's off): decode() and forward_n()
// past position 64 replay their layers and lm head as one hipGraph a card.
//
// Hooks for DFlash2 (phase 2) and vision (phase 3):
//   - set_tap_layers: the residual stream entering the listed layers (llama.cpp's t_layer_inp[il], what dflash2 reads
//     for target_layers), captured by every pass into tap_buffer() [tap_rows()][n_taps * n_embd] on the home card;
//     on_tap, when set, is called after each pass is queued (each prefill chunk too) with the rows' device pointer.
//   - prefill_embd / step_embd / forward_n_embd: rows of input embeddings (host, n_embd floats each, as llama.cpp's
//     build_inp_embd gives them: token_embd rows or the projector's image rows) instead of token ids; the unweighted
//     embedding rms norm is applied to every row as to token rows. embed_host() gives the token rows for merging.
//   - forward_n up to NMAX = 24 columns (matvecs in launches of <= CMAX columns, mv_wide.inc's 5..8-column kernels) for
//     MTP-free speculative verify: prompt lookup (g9-gen --lookup, G9_LOOKUP_STRIP in g9-server) or DFlash2 drafts.
//
// Wave 2A speed knobs (env, read at construction):
//   G9_GL_W4=n (default 2)    forward_n / prefill heads / lm_head_raw of >= n columns run the Q4_K matvecs through k_gl_w4
//                             (gl_w4.{h,hip}): the weights read once for up to 16 columns, the q8_1 products in packed int16
//                             (v_pk_mad_i16, no v_dot4 on gfx900). Exact integer dot products, the float sums grouped
//                             differently from mv_q8's (no bug: test_dflash2 [4]), so at n = 2 a verify column's logits are
//                             not decode()'s bits, and 52 layers of q8_1 re-quantisation grow the last-bit gap to ~0.2 in the
//                             logits. n = 1: decode runs every Q4_K product there too (no mv_q8_glu / mv_q8_pair), and since a
//                             k_gl_w4 column's sum does not depend on the launch's width, forward_n == decode() bit for bit
//                             again (g9-gen --check-n), at whatever decode speed k_gl_w4<1> has. 0: off (mv_q8 everywhere).
//   G9_GL_VERIFY_GEMM=n (0)   forward_n of >= n columns through the prefill GEMM (fp16 dequant + rocBLAS) instead.
//   G9_GL_GEMM_F16 (1)        set G9_GEMM_F16=1 (unless already set): fp16 products for every K (Glimmer's 6656 / 9984 are
//                             past gemm.hip's 4096 default, which ran them at half rate in fp32).
//   G9_GL_GEMM_OWNQ (1)       the prefill GEMM's dequantising stream on a hardware queue of its own (overlaps rocBLAS).
//   G9_GL_ATTN_V2 (1)         decode / verify attention through k_gl_attn_v2: a K / V load serves 16 q heads of up to 4 columns, QK and
//                             PV in packed fp16; at most 128 chunks a column unless G9_GL_NCH is set. 0: k_gl_attn (a column a block).
//                             Either way forward_n == decode() bit for bit; the two kernels' logits differ in the last bits.
//   G9_RS_P2P (2)             tensor split all-reduce buffers in the reading card's VRAM, written over P2P (tsplit.inc; four cards: comm_n.h).
//
// Wave 23 VRAM & context capacity knobs (all opt-in, default off = 100% bit-identical to baseline):
//   G9_GL_VISION_LAZY (0)     1: zero-idle-VRAM streaming ViT-G/14 vision tower (allocates 2-slot streaming buffers transiently
//                             only during image encode(), freeing ~1.21 GiB idle VRAM on Card 0 for text-only KV).
//   G9_GL_SWA_KV (f16)        q8_0: compress all 39 sliding-window attention layers' K/V cache to symmetric q8_0 per 32-dim block
//                             (136 B/head/tok vs 256 B f16: 1.88x smaller per slot across all decode, verify, tree, batch and prefill paths).
//   G9_GL_HOST_LAYERS (0)     N or auto: keep FFN matrices (ffn_gate/up/down) of the last N layers in zero-copy mapped pinned host RAM
//                             (hipHostMallocMapped | hipHostMallocPortable, GPU-readable over GTT) so 30B fits on a single 16 GiB MI25.
//
// Wave 24 Track C knobs (all opt-in, default off = 100% bit-identical to baseline):
//   G9_GL_HOST_PREFETCH (1 on gfx900, else 0) 1: zero-stall async ping-pong HBM2 staging for G9_GL_HOST_LAYERS (DMAs offloaded FFN layers on copy_st_
//                                 into 1 or 2 HBM2 staging slots overlapped behind earlier HBM2 layers; falls back to direct GTT if VRAM is tight).
//   G9_GL_HOST_PREFETCH_SLOTS (0) 1 | 2 | auto (0): number of HBM2 staging slots for G9_GL_HOST_PREFETCH=1.
//   G9_GL_HOST_PREFETCH_LEAD (0)  N | auto (0): layers ahead of first offloaded layer to start prefetching (0 = layer 0, max overlap).
//   G9_GL_KV_PAGED (0)            1: live GPU paged CoW global KV cache across all slots using KvBlockArena (64-token pages, f16/q8_0/f16-q8_0/rotor4).
//   G9_GL_KV_PAGES (auto)         N | auto: physical 64-token pages in the shared global KV pool when G9_GL_KV_PAGED=1.
#pragma once
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace g9 {

// ---- Token-tree speculative verification (G9_GL_TREE=1; max 16 nodes) ----
// Node 0 is the root (the current pending token at pos0). Every node i > 0 satisfies 0 <= parent[i] < i,
// depth[0] = 0, depth[i] = depth[parent[i]] + 1, and mask[i] has bit j set iff node j is an ancestor of
// or equal to node i within the tree (so bit 0 and bit i are set, and no bit > i is set).
struct GlTreeSpec {
    static constexpr int MAX_NODES = 16;
    int n_nodes = 0;                 // 1 .. MAX_NODES
    int32_t tok[MAX_NODES] = {};
    int8_t parent[MAX_NODES] = {};   // parent[0] = -1, 0 <= parent[i] < i
    int8_t depth[MAX_NODES] = {};    // depth[0] = 0, depth[i] = depth[parent[i]] + 1
    uint16_t mask[MAX_NODES] = {};   // bit j set iff node j is ancestor of or equal to node i

    void init_root(int32_t root_tok) {
        n_nodes = 1;
        tok[0] = root_tok;
        parent[0] = -1;
        depth[0] = 0;
        mask[0] = 1u;
    }

    int find_child(int parent_idx, int32_t token) const {
        if (parent_idx < 0 || parent_idx >= n_nodes) return -1;
        for (int i = parent_idx + 1; i < n_nodes; ++i)
            if (parent[i] == parent_idx && tok[i] == token) return i;
        return -1;
    }

    // Add a child node under parent_idx. Returns the new node index, or -1 if full/invalid/duplicate sibling.
    int add_node(int32_t token, int parent_idx) {
        if (n_nodes <= 0 || n_nodes >= MAX_NODES) return -1;
        if (parent_idx < 0 || parent_idx >= n_nodes) return -1;
        if (find_child(parent_idx, token) >= 0) return -1;
        const int idx = n_nodes++;
        tok[idx] = token;
        parent[idx] = (int8_t) parent_idx;
        depth[idx] = (int8_t) (depth[parent_idx] + 1);
        mask[idx] = (uint16_t) (mask[parent_idx] | (1u << idx));
        return idx;
    }

    // Recompute depth[] and mask[] from n_nodes and parent[], and verify all structural invariants.
    bool finalize() {
        if (n_nodes < 1 || n_nodes > MAX_NODES) return false;
        if (parent[0] != -1) return false;
        depth[0] = 0;
        mask[0] = 1u;
        for (int i = 1; i < n_nodes; ++i) {
            const int p = parent[i];
            if (p < 0 || p >= i) return false;
            depth[i] = (int8_t) (depth[p] + 1);
            mask[i] = (uint16_t) (mask[p] | (1u << i));
        }
        return valid();
    }

    bool valid() const {
        if (n_nodes < 1 || n_nodes > MAX_NODES) return false;
        if (parent[0] != -1 || depth[0] != 0 || mask[0] != 1u) return false;
        for (int i = 1; i < n_nodes; ++i) {
            const int p = parent[i];
            if (p < 0 || p >= i) return false;
            if (depth[i] != depth[p] + 1) return false;
            if (mask[i] != (uint16_t) (mask[p] | (1u << i))) return false;
            for (int j = p + 1; j < i; ++j)
                if (parent[j] == p && tok[j] == tok[i]) return false;
        }
        return true;
    }

    bool is_linear() const {
        if (n_nodes < 1 || n_nodes > MAX_NODES) return false;
        for (int i = 1; i < n_nodes; ++i) if (parent[i] != i - 1) return false;
        return true;
    }

    int max_depth() const {
        int md = 0;
        for (int i = 0; i < n_nodes; ++i) if (depth[i] > md) md = depth[i];
        return md;
    }

    static GlTreeSpec linear(const int32_t * toks, int n) {
        GlTreeSpec t;
        if (n < 1 || n > MAX_NODES) return t;
        t.init_root(toks[0]);
        for (int i = 1; i < n; ++i) t.add_node(toks[i], i - 1);
        return t;
    }
};

// Compact POD tree metadata passed to GPU kernels by value (or written to device global g_gl_tree for HIP graphs).
struct GlTreeMeta {
    static constexpr int MAX = GlTreeSpec::MAX_NODES;
    int n = 0;
    int8_t depth[MAX] = {};
    uint16_t mask[MAX] = {};
    static GlTreeMeta from(const GlTreeSpec & t) {
        GlTreeMeta m{};
        m.n = t.n_nodes;
        for (int i = 0; i < t.n_nodes && i < MAX; ++i) {
            m.depth[i] = t.depth[i];
            m.mask[i] = t.mask[i];
        }
        return m;
    }
};

// Ordered ascending row-copy plan for commit_tree KV/tap compaction (src != dst only; safe in-place).
struct GlCompactPlan {
    static constexpr int MAX_MOVES = GlTreeSpec::MAX_NODES;
    int n_moves = 0;
    int src[MAX_MOVES] = {};
    int dst[MAX_MOVES] = {};
};

inline bool gl_tree_path_valid(const GlTreeSpec & tree, const int * accepted_nodes, int n_acc) {
    if (!tree.valid()) return false;
    if (n_acc == 0) return true;
    if (n_acc < 0 || n_acc > tree.n_nodes || !accepted_nodes) return false;
    if (accepted_nodes[0] != 0) return false;
    for (int d = 1; d < n_acc; ++d) {
        const int u = accepted_nodes[d];
        if (u <= accepted_nodes[d - 1] || u >= tree.n_nodes) return false;
        if (tree.parent[u] != accepted_nodes[d - 1]) return false;
    }
    return true;
}

inline GlCompactPlan gl_compact_plan_global(const int * accepted_nodes, int n_acc, int pos0) {
    GlCompactPlan p{};
    for (int d = 0; d < n_acc; ++d) {
        const int s = pos0 + accepted_nodes[d], t = pos0 + d;
        if (s != t) { p.src[p.n_moves] = s; p.dst[p.n_moves] = t; ++p.n_moves; }
    }
    return p;
}

inline GlCompactPlan gl_compact_plan_swa(const int * accepted_nodes, int n_acc, int pos0, int W) {
    GlCompactPlan p{};
    if (W <= 0) return p;
    for (int d = 0; d < n_acc; ++d) {
        const int s = (pos0 + accepted_nodes[d]) % W, t = (pos0 + d) % W;
        if (s != t) { p.src[p.n_moves] = s; p.dst[p.n_moves] = t; ++p.n_moves; }
    }
    return p;
}

inline GlCompactPlan gl_compact_plan_lbwin(const int * accepted_nodes, int n_acc, int pos0, int n_sink, int n_ring) {
    GlCompactPlan p{};
    auto wrow = [&](int pos) { return pos < n_sink ? pos : n_sink + pos % n_ring; };
    for (int d = 0; d < n_acc; ++d) {
        const int s = wrow(pos0 + accepted_nodes[d]), t = wrow(pos0 + d);
        if (s != t) { p.src[p.n_moves] = s; p.dst[p.n_moves] = t; ++p.n_moves; }
    }
    return p;
}

inline GlCompactPlan gl_compact_plan_taps(const int * accepted_nodes, int n_acc) {
    GlCompactPlan p{};
    for (int d = 0; d < n_acc; ++d) {
        const int s = accepted_nodes[d], t = d;
        if (s != t) { p.src[p.n_moves] = s; p.dst[p.n_moves] = t; ++p.n_moves; }
    }
    return p;
}

// Walk a verified token tree from root node 0. draw(node_idx) draws the target token from that node's logits
// (updating sampler/grammar/budget ONCE per accepted step). ends(tok) marks a stop/budget-ending token.
// Writes accepted node indices into acc_nodes[0..a] (acc_nodes[0] = 0) and their tokens into acc_toks[0..a],
// sets next to the final drawn bonus token, and returns a = number of accepted draft tokens (total committed = 1 + a).
template <class Draw, class Ends>
int gl_tree_verify(const GlTreeSpec & tree, Draw && draw, Ends && ends, int * acc_nodes, int32_t * acc_toks, int32_t & next) {
    int u = 0, a = 0;
    acc_nodes[0] = 0;
    acc_toks[0] = tree.tok[0];
    for (;;) {
        next = draw(u);
        if (ends(next)) return a;
        const int child = tree.find_child(u, next);
        if (child < 0) return a;
        ++a;
        acc_nodes[a] = child;
        acc_toks[a] = next;
        u = child;
    }
}

// Inject a secondary linear draft branch (e.g., LookupIndex / NgramStack) into an existing GlTreeSpec starting at root 0.
// Shares any matching prefix nodes with the existing tree, deduplicates siblings, stops at negative tokens or budget.
// Returns the number of new nodes added to tree (0 if fully shared or no room).
inline int gl_tree_merge_branch(GlTreeSpec & tree, const int32_t * branch, int n_branch, int max_nodes, int max_add = GlTreeSpec::MAX_NODES) {
    if (!branch || n_branch <= 0 || tree.n_nodes <= 0) return 0;
    max_nodes = std::min(max_nodes, GlTreeSpec::MAX_NODES);
    int cur = 0, added = 0;
    for (int j = 0; j < n_branch; ++j) {
        if (branch[j] < 0) break;
        const int ex = tree.find_child(cur, branch[j]);
        if (ex >= 0) {
            cur = ex;
            continue;
        }
        if (tree.n_nodes >= max_nodes || added >= max_add) break;
        const int idx = tree.add_node(branch[j], cur);
        if (idx < 0) break;
        cur = idx;
        ++added;
    }
    return added;
}

// ---- Wave 23 Track B: VRAM & Context Capacity helpers (host-only safe, shared by GPU kernels, fit & unit tests) ----

// 1. G9_GL_VISION_LAZY (default 0): zero-idle-VRAM streaming GPU vision tower.
inline bool gl_parse_vision_lazy(const char * v) {
    if (!v || !*v) return false;
    return std::atoi(v) != 0;
}
inline bool gl_env_vision_lazy() { return gl_parse_vision_lazy(std::getenv("G9_GL_VISION_LAZY")); }
inline size_t gl_vision_idle_vram_bytes(bool lazy, size_t eager_vram_bytes) { return lazy ? 0 : eager_vram_bytes; }

// 2. G9_GL_SWA_KV=f16|q8_0 (default f16): symmetric q8_0 per 32-dim block for all SWA layers.
// Layout per (token, kv_head) row of D = 128 dims: int8_t q[128] + uint16_t sc[4] (IEEE-754 fp16) = 136 bytes (8-byte aligned).
constexpr int GL_SWA_Q8_BLOCK = 32;
constexpr size_t gl_swa_q8_row_bytes(int D) { return (size_t) D + (size_t) (D / GL_SWA_Q8_BLOCK) * 2; }
constexpr size_t gl_swa_row_bytes(bool swa_q8, int D) { return swa_q8 ? gl_swa_q8_row_bytes(D) : (size_t) D * 2; }
constexpr size_t GL_SWA_Q8_ROW_BYTES = gl_swa_q8_row_bytes(128);
static_assert(GL_SWA_Q8_ROW_BYTES == 136, "SWA q8_0 head row must be 136 bytes");
static_assert(gl_swa_row_bytes(false, 128) == 256, "SWA f16 head row must be 256 bytes");

inline bool gl_parse_swa_kv(const char * v) {
    if (!v || !*v || std::strcmp(v, "f16") == 0) return false;
    if (std::strcmp(v, "q8_0") == 0) return true;
    throw std::runtime_error(std::string("G9_GL_SWA_KV=") + v + ": expected f16 or q8_0");
}
inline bool gl_env_swa_kv_q8() { return gl_parse_swa_kv(std::getenv("G9_GL_SWA_KV")); }

// IEEE-754 f32 <-> f16 (ties to even, matching kv_rotor.h's kvr_f2h / kvr_h2f bit-for-bit on host)
inline uint16_t gl_f32_to_f16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sg = (u >> 16) & 0x8000u, a = u & 0x7fffffffu;
    if (a >= 0x7f800000u) return (uint16_t) (sg | (a > 0x7f800000u ? 0x7e00u : 0x7c00u));
    if (a >= 0x477ff000u) return (uint16_t) (sg | 0x7c00u);
    if (a < 0x38800000u) {
        float af;
        std::memcpy(&af, &a, 4);
        return (uint16_t) (sg | (uint32_t) std::rintf(af * 16777216.0f));
    }
    const uint32_t m = a - 0x38000000u;
    return (uint16_t) (sg | ((m + 0x0fffu + ((m >> 13) & 1u)) >> 13));
}
inline float gl_f16_to_f32(uint16_t h) {
    const uint32_t sg = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 0x3ffu;
    uint32_t u;
    if (e == 0) {
        const float sub = (float) m * (1.0f / 16777216.0f);
        std::memcpy(&u, &sub, 4);
        u |= sg;
    } else {
        u = sg | (e == 31u ? 0x7f800000u : (e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Host reference pack/unpack for SWA q8_0 rows (matches GPU gl_swa_q8_store / gl_swa_q8_open bit-for-bit)
inline void gl_swa_q8_pack(const float * x, int D, uint8_t * row) {
    const int nb = D / GL_SWA_Q8_BLOCK;
    for (int b = 0; b < nb; ++b) {
        const float * xb = x + b * GL_SWA_Q8_BLOCK;
        float amax = 0.0f;
        for (int i = 0; i < GL_SWA_Q8_BLOCK; ++i) {
            const float a = std::fabs(xb[i]);
            if (a > amax) amax = a;
        }
        const uint16_t sh = gl_f32_to_f16(amax * (1.0f / 127.0f));
        const float sf = gl_f16_to_f32(sh);
        const float inv = sf > 0.0f ? 1.0f / sf : 0.0f;
        std::memcpy(row + D + b * 2, &sh, 2);
        for (int i = 0; i < GL_SWA_Q8_BLOCK; ++i) {
            const float v = std::rintf(xb[i] * inv);
            const int q = (int) std::max(-127.0f, std::min(127.0f, v));
            row[b * GL_SWA_Q8_BLOCK + i] = (uint8_t) (int8_t) q;
        }
    }
}
inline void gl_swa_q8_unpack(const uint8_t * row, int D, float * out) {
    const int nb = D / GL_SWA_Q8_BLOCK;
    for (int b = 0; b < nb; ++b) {
        uint16_t sh;
        std::memcpy(&sh, row + D + b * 2, 2);
        const float sf = gl_f16_to_f32(sh);
        for (int i = 0; i < GL_SWA_Q8_BLOCK; ++i)
            out[b * GL_SWA_Q8_BLOCK + i] = sf * (float) (int8_t) row[b * GL_SWA_Q8_BLOCK + i];
    }
}

// 3. G9_GL_HOST_LAYERS=0|N|auto (default 0): keep FFN weights (gate/up/down) of last N layers in pinned mapped GTT RAM.
struct GlHostLayersSpec {
    bool is_auto = false;
    int explicit_n = 0;
    bool was_set = false;
};

inline GlHostLayersSpec gl_parse_host_layers(const char * v) {
    GlHostLayersSpec s{};
    if (!v || !*v) return s;
    s.was_set = true;
    if (std::strcmp(v, "auto") == 0) { s.is_auto = true; return s; }
    char * end = nullptr;
    const bool digit0 = v[0] >= '0' && v[0] <= '9';
    const long val = digit0 ? std::strtol(v, &end, 10) : -1;
    if (!digit0 || !end || *end != '\0' || end == v || val < 0 || val > 10000)
        throw std::runtime_error(std::string("G9_GL_HOST_LAYERS=") + v + ": expected non-negative integer or \"auto\"");
    s.explicit_n = (int) val;
    return s;
}
inline GlHostLayersSpec gl_env_host_layers() { return gl_parse_host_layers(std::getenv("G9_GL_HOST_LAYERS")); }

struct GlHostLayersPlan {
    int n_layers = 0;
    size_t saved_bytes = 0;
};

inline GlHostLayersPlan gl_plan_host_layers(const GlHostLayersSpec & spec, size_t free_vram, size_t non_weight_bytes,
                                            size_t total_weight_bytes, const std::vector<size_t> & ffn_layer_bytes) {
    const int L = (int) ffn_layer_bytes.size();
    GlHostLayersPlan plan{};
    if (!spec.is_auto) {
        plan.n_layers = std::max(0, std::min(L, spec.explicit_n));
        for (int il = L - plan.n_layers; il < L; ++il) plan.saved_bytes += ffn_layer_bytes[(size_t) il];
        return plan;
    }
    const size_t total_need = total_weight_bytes + non_weight_bytes;
    if (total_need <= free_vram) return plan;
    const size_t deficit = total_need - free_vram;
    for (int il = L - 1; il >= 0 && plan.saved_bytes < deficit; --il) {
        plan.saved_bytes += ffn_layer_bytes[(size_t) il];
        ++plan.n_layers;
    }
    return plan;
}

inline int gl_tensor_layer_idx(const std::string & name) {
    if (name.rfind("blk.", 0) != 0) return -1;
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos || dot == 4) return -1;
    int il = 0;
    for (size_t i = 4; i < dot; ++i) {
        if (name[i] < '0' || name[i] > '9') return -1;
        il = il * 10 + (name[i] - '0');
    }
    return il;
}
inline bool gl_is_ffn_weight_name(const std::string & name) {
    for (const char * s : {".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight"}) {
        const size_t n = std::strlen(s);
        if (name.size() > n && name.compare(name.size() - n, n, s) == 0) return true;
    }
    return false;
}
inline bool gl_is_host_ffn_tensor(const std::string & name, int n_layer, int host_layers) {
    if (host_layers <= 0) return false;
    if (!gl_is_ffn_weight_name(name)) return false;
    const int il = gl_tensor_layer_idx(name);
    return il >= 0 && il >= n_layer - host_layers && il < n_layer;
}

// ---- Wave 24 Track C: Host-Layer Ping-Pong Prefetch & Paged CoW Global KV helpers (host-only safe) ----

// 1. G9_GL_HOST_PREFETCH=0|1, G9_GL_HOST_PREFETCH_SLOTS=1|2|auto, G9_GL_HOST_PREFETCH_LEAD=N|auto
struct GlHostPrefetchSpec {
    bool enabled = false;
    int req_slots = 0;   // 0 = auto (up to 2), 1 = single-slot, 2 = 2-slot ping-pong
    int req_lead = 0;    // 0 = auto (start at layer 0 for maximum PCIe overlap), >0 = lead layers ahead of first_host
};

inline bool gl_parse_host_prefetch(const char * v) {
#ifdef G9_GFX900
    if (!v || !*v) return true;
#else
    if (!v || !*v) return false;
#endif
    if (std::strcmp(v, "0") == 0) return false;
    if (std::strcmp(v, "1") == 0) return true;
    throw std::runtime_error(std::string("G9_GL_HOST_PREFETCH=") + v + ": expected 0 or 1");
}
inline int gl_parse_host_prefetch_slots(const char * v) {
    if (!v || !*v || std::strcmp(v, "auto") == 0 || std::strcmp(v, "0") == 0) return 0;
    if (std::strcmp(v, "1") == 0) return 1;
    if (std::strcmp(v, "2") == 0) return 2;
    throw std::runtime_error(std::string("G9_GL_HOST_PREFETCH_SLOTS=") + v + ": expected 1, 2, or \"auto\"");
}
inline int gl_parse_host_prefetch_lead(const char * v) {
    if (!v || !*v || std::strcmp(v, "auto") == 0 || std::strcmp(v, "0") == 0) return 0;
    char * end = nullptr;
    const bool digit0 = v[0] >= '0' && v[0] <= '9';
    const long val = digit0 ? std::strtol(v, &end, 10) : -1;
    if (!digit0 || !end || *end != '\0' || end == v || val < 0 || val > 10000)
        throw std::runtime_error(std::string("G9_GL_HOST_PREFETCH_LEAD=") + v + ": expected non-negative integer or \"auto\"");
    return (int) val;
}
inline GlHostPrefetchSpec gl_env_host_prefetch() {
    GlHostPrefetchSpec s{};
    s.enabled = gl_parse_host_prefetch(std::getenv("G9_GL_HOST_PREFETCH"));
    s.req_slots = gl_parse_host_prefetch_slots(std::getenv("G9_GL_HOST_PREFETCH_SLOTS"));
    s.req_lead = gl_parse_host_prefetch_lead(std::getenv("G9_GL_HOST_PREFETCH_LEAD"));
    return s;
}

struct GlHostPrefetchPlan {
    bool active = false;
    bool fallback_oom = false;     // enabled with host_layers > 0, but free_vram < 1 slot + headroom
    int n_slots = 0;               // 0, 1, or 2 HBM2 staging buffers
    int first_host = 0;            // n_layer - host_layers
    int trigger_layer = 0;         // layer index at which initial prefetches are issued (<= first_host)
    int lead_layers = 0;           // first_host - trigger_layer
    size_t slot_bytes = 0;         // bytes per staging slot (max single offloaded FFN layer byte size)
    size_t total_vram_bytes = 0;   // n_slots * slot_bytes

    int slot_for(int il) const { return (active && n_slots > 0 && il >= first_host) ? ((il - first_host) % n_slots) : -1; }
    int next_after(int il, int n_layer) const {
        if (!active || il < first_host) return -1;
        const int nx = il + n_slots;
        return nx < n_layer ? nx : -1;
    }
};

inline GlHostPrefetchPlan gl_plan_host_prefetch(const GlHostPrefetchSpec & spec, int n_layer, int host_layers,
                                                size_t max_layer_bytes, size_t free_vram,
                                                size_t vram_headroom = (size_t) 64 << 20) {
    GlHostPrefetchPlan p{};
    if (!spec.enabled || host_layers <= 0 || n_layer <= 0 || max_layer_bytes == 0) return p;
    host_layers = std::min(host_layers, n_layer);
    p.first_host = n_layer - host_layers;
    p.slot_bytes = max_layer_bytes;

    const size_t usable = free_vram > vram_headroom ? (free_vram - vram_headroom) : 0;
    const int max_by_vram = (int) std::min<size_t>(2, usable / max_layer_bytes);
    const int want = spec.req_slots > 0 ? std::min(spec.req_slots, host_layers) : std::min(2, host_layers);
    const int granted = std::min(want, max_by_vram);
    if (granted <= 0) {
        p.fallback_oom = true;
        return p;
    }
    p.active = true;
    p.n_slots = granted;
    p.total_vram_bytes = (size_t) granted * max_layer_bytes;
    p.trigger_layer = spec.req_lead > 0 ? std::max(0, p.first_host - spec.req_lead) : 0;
    p.lead_layers = p.first_host - p.trigger_layer;
    return p;
}

// 2. G9_GL_KV_PAGED=0|1, G9_GL_KV_PAGES=N|auto: 64-token paged CoW global KV pool
constexpr int GL_KV_PAGE_SIZE  = 64;
constexpr int GL_KV_PAGE_SHIFT = 6;
constexpr int GL_KV_PAGE_MASK  = GL_KV_PAGE_SIZE - 1;
static_assert((1 << GL_KV_PAGE_SHIFT) == GL_KV_PAGE_SIZE, "GL_KV_PAGE_SIZE must match GL_KV_PAGE_SHIFT");

inline bool gl_parse_kv_paged(const char * v) {
    if (!v || !*v || std::strcmp(v, "0") == 0) return false;
    if (std::strcmp(v, "1") == 0) return true;
    throw std::runtime_error(std::string("G9_GL_KV_PAGED=") + v + ": expected 0 or 1");
}
inline bool gl_env_kv_paged() { return gl_parse_kv_paged(std::getenv("G9_GL_KV_PAGED")); }

struct GlKvPagesSpec {
    bool is_auto = true;
    size_t explicit_pages = 0;
    bool was_set = false;
};

inline GlKvPagesSpec gl_parse_kv_pages(const char * v) {
    GlKvPagesSpec s{};
    if (!v || !*v) return s;
    s.was_set = true;
    if (std::strcmp(v, "auto") == 0 || std::strcmp(v, "0") == 0) { s.is_auto = true; return s; }
    char * end = nullptr;
    const bool digit0 = v[0] >= '0' && v[0] <= '9';
    const long long val = digit0 ? std::strtoll(v, &end, 10) : -1;
    if (!digit0 || !end || *end != '\0' || end == v || val < 1 || val > 10000000)
        throw std::runtime_error(std::string("G9_GL_KV_PAGES=") + v + ": expected positive integer or \"auto\"");
    s.is_auto = false;
    s.explicit_pages = (size_t) val;
    return s;
}
inline GlKvPagesSpec gl_env_kv_pages() { return gl_parse_kv_pages(std::getenv("G9_GL_KV_PAGES")); }

inline size_t gl_plan_kv_pages(const GlKvPagesSpec & spec, int n_ctx, int n_slots, size_t bytes_per_page,
                               size_t free_vram, size_t vram_reserve = (size_t) 256 << 20) {
    const size_t pages_per_slot = (size_t) ((std::max(1, n_ctx) + GL_KV_PAGE_MASK) >> GL_KV_PAGE_SHIFT);
    const size_t full_pages = (size_t) std::max(1, n_slots) * pages_per_slot;
    if (!spec.is_auto) return spec.explicit_pages;
    if (bytes_per_page == 0 || free_vram == 0) return full_pages;
    const size_t usable = free_vram > vram_reserve ? (free_vram - vram_reserve) : 0;
    const size_t fit = usable / bytes_per_page;
    const size_t min_pages = std::min(full_pages, std::max<size_t>((size_t) std::max(1, n_slots) * 2, 16));
    return std::max(min_pages, std::min(full_pages, fit));
}

inline int gl_paged_phys_row(const int32_t * page_tbl, int logical_pos) {
    return (page_tbl[logical_pos >> GL_KV_PAGE_SHIFT] << GL_KV_PAGE_SHIFT) | (logical_pos & GL_KV_PAGE_MASK);
}

inline GlCompactPlan gl_compact_plan_paged(const int * accepted_nodes, int n_acc, int pos0, const int32_t * page_tbl) {
    GlCompactPlan p{};
    for (int d = 0; d < n_acc; ++d) {
        const int ls = pos0 + accepted_nodes[d], lt = pos0 + d;
        if (ls != lt) {
            const int ps = gl_paged_phys_row(page_tbl, ls);
            const int pt = gl_paged_phys_row(page_tbl, lt);
            if (ps != pt) { p.src[p.n_moves] = ps; p.dst[p.n_moves] = pt; ++p.n_moves; }
        }
    }
    return p;
}

struct GlPagedStats {
    size_t max_pages = 0;
    size_t used_pages = 0;
    size_t cached_pages = 0;
    size_t free_pages = 0;
    size_t total_logical_pages = 0;
    size_t shared_pages_saved = 0;
    uint64_t lru_hits = 0;
    uint64_t cow_copies = 0;
};

// ---- Wave 25 Track B: High-Quant VRAM Savings, Phase-Aliased Scratch & Accurate Budget Planner (host-only safe) ----

inline bool gl_parse_vram_tight(const char * v) { return v && *v && std::atoi(v) != 0; }
inline bool gl_env_vram_tight() { return gl_parse_vram_tight(std::getenv("G9_VRAM_TIGHT")); }

inline bool gl_parse_gemm_1slot(const char * v, bool vram_tight) {
    if (!v || !*v) return vram_tight;
    return std::atoi(v) != 0;
}
inline bool gl_env_gemm_1slot() { return gl_parse_gemm_1slot(std::getenv("G9_GEMM_1SLOT"), gl_env_vram_tight()); }

inline bool gl_parse_gemm_transient(const char * v) { return v && *v && std::atoi(v) != 0; }
inline bool gl_env_gemm_transient() { return gl_parse_gemm_transient(std::getenv("G9_GEMM_TRANSIENT")); }

// G9_GL_GEMM_NOFUSE=0|1 (default: 1 when G9_VRAM_TIGHT=1, else 0):
// Splits prefill FFN gate+up (2*F*E) into two separate Gemm calls (F*E each), halving peak Gemm weight slot bytes.
inline bool gl_parse_gemm_nofuse(const char * v, bool vram_tight) {
    if (!v || !*v) return vram_tight;
    return std::atoi(v) != 0;
}
inline bool gl_env_gemm_nofuse() { return gl_parse_gemm_nofuse(std::getenv("G9_GL_GEMM_NOFUSE"), gl_env_vram_tight()); }

// Wave 26 Track E: Glimmer prefill crossover & fused dequant-in-register GEMM controls (host-only safe).
//   G9_GL_PF_MIN=N (fallback: G9_PF_MIN, default: 25 = NMAX + 1):
//     Prompts shorter than pf_min run through gl_w4 decode/verify matvecs (chunked at 16 when all_w4);
//     prompts >= pf_min run through prefill GEMM (including 16..24 when G9_GL_PF_MIN <= 24).
//   G9_GL_PF_FUSED=0|1|auto (default: auto -> honors G9_GEMM_FUSED if set, else 1 under G9_VRAM_TIGHT=1, else 0):
//     Uses gemm_f16_fused (Q4_K/Q5_K/Q6_K/Q8_0, zero FP16 dequant weight slots & zero rocBLAS workspace).
inline int gl_parse_pf_min(const char * gl_v, const char * global_v, int default_v = 25) {
    const char * v = (gl_v && *gl_v) ? gl_v : ((global_v && *global_v) ? global_v : nullptr);
    const char * name = (gl_v && *gl_v) ? "G9_GL_PF_MIN" : "G9_PF_MIN";
    if (!v) return default_v;
    char * end = nullptr;
    const bool digit0 = v[0] >= '0' && v[0] <= '9';
    const long val = digit0 ? std::strtol(v, &end, 10) : -1;
    if (!digit0 || !end || *end != '\0' || end == v || val < 0 || val > 65536)
        throw std::runtime_error(std::string(name) + "=" + v + ": expected integer in 0..65536");
    return (int) val;
}
inline int gl_env_pf_min(int default_v = 25) {
    return gl_parse_pf_min(std::getenv("G9_GL_PF_MIN"), std::getenv("G9_PF_MIN"), default_v);
}

inline bool gl_parse_pf_fused(const char * gl_v, const char * global_v, bool vram_tight) {
    if (gl_v && *gl_v && std::strcmp(gl_v, "auto") != 0) {
        if (std::strcmp(gl_v, "0") == 0) return false;
        if (std::strcmp(gl_v, "1") == 0) return true;
        throw std::runtime_error(std::string("G9_GL_PF_FUSED=") + gl_v + ": expected 0, 1, or \"auto\"");
    }
    if (global_v && *global_v) return std::strcmp(global_v, "0") != 0;
    return vram_tight;
}
inline bool gl_env_pf_fused(bool vram_tight) {
    return gl_parse_pf_fused(std::getenv("G9_GL_PF_FUSED"), std::getenv("G9_GEMM_FUSED"), vram_tight);
}

struct GlPrefillChunkPlan {
    bool use_gemm = false;
    int chunk = 24;
    bool chunk_gemm(int nt, int pf_min, int nmax) const {
        return use_gemm && (nt >= pf_min || nt > nmax);
    }
};
inline GlPrefillChunkPlan gl_prefill_chunk_plan(int n, int pf_min, int pm, int nmax, bool all_w4_active) {
    GlPrefillChunkPlan p{};
    if (n < pf_min) {
        p.use_gemm = false;
        p.chunk = all_w4_active ? std::min(16, nmax) : nmax;
    } else {
        p.use_gemm = true;
        p.chunk = std::max(1, pm);
    }
    return p;
}

// G9_GL_SCRATCH_ALIAS=0|1 (default: 1):
// Aliases attention scratch {q_, g_, ao_, k_, v_} with FFN up-buffer fu_ inside one 256B-aligned phase arena
// (disjoint from fg_, which holds qkvg during pf_f16 attention; fixed pointers -> 100% HIP-graph safe),
// and right-sizes q8_ to max(T * q8(E), NMAX * q8(max(E, F, HQ))).
inline bool gl_parse_scratch_alias(const char * v) {
    if (!v || !*v) return true;
    return std::atoi(v) != 0;
}
inline bool gl_env_scratch_alias() { return gl_parse_scratch_alias(std::getenv("G9_GL_SCRATCH_ALIAS")); }

constexpr size_t gl_align256(size_t n) { return (n + 255u) & ~(size_t) 255u; }
constexpr size_t gl_q8_row_bytes(int64_t width) { return (size_t) ((width + 31) / 32) * 36u; }

struct GlScratchLayout {
    size_t q_off = 0, q_bytes = 0;
    size_t g_off = 0, g_bytes = 0;
    size_t ao_off = 0, ao_bytes = 0;
    size_t k_off = 0, k_bytes = 0;
    size_t v_off = 0, v_bytes = 0;
    size_t fg_bytes = 0;
    size_t fu_bytes = 0;       // logical fu_ byte size (stored at offset 0 of arena when aliased)
    size_t arena_bytes = 0;    // max(align256(fu_bytes), end of {q_, g_, ao_, k_, v_})
    size_t q8_bytes = 0;
    size_t total_bytes = 0;    // total allocated bytes for {q_, g_, ao_, k_, v_, fg_, fu_, q8_}
    size_t baseline_bytes = 0; // unaliased original glimmer.hip allocation
    bool aliased = false;
};

inline GlScratchLayout gl_plan_scratch_layout(size_t T, size_t E, size_t F, size_t HQ, size_t HK, size_t nmax,
                                              size_t w4y_f_bytes, bool all_pf_f16, bool gemm_nofuse, bool scratch_alias) {
    GlScratchLayout L{};
    L.aliased = scratch_alias;
    const size_t q8_max = gl_q8_row_bytes((int64_t) std::max({E, F, HQ}));
    const size_t base_q = T * HQ * 4, base_g = T * HQ * 4, base_ao = T * HQ * 4;
    const size_t base_k = T * HK * 4, base_v = T * HK * 4;
    const size_t base_fg = std::max(T * F * 4, w4y_f_bytes);
    const size_t base_fu = T * F * 4;
    const size_t base_q8 = T * q8_max;
    L.baseline_bytes = base_q + base_g + base_ao + base_k + base_v + base_fg + base_fu + base_q8;

    if (!scratch_alias) {
        L.q_bytes = base_q; L.g_bytes = base_g; L.ao_bytes = base_ao;
        L.k_bytes = base_k; L.v_bytes = base_v;
        L.fg_bytes = base_fg; L.fu_bytes = base_fu; L.q8_bytes = base_q8;
        L.arena_bytes = base_fu;
        L.total_bytes = L.baseline_bytes;
        return L;
    }

    L.q_bytes  = all_pf_f16 ? std::max(T * HQ * 2, nmax * HQ * 4) : base_q;
    L.g_bytes  = all_pf_f16 ? (nmax * HQ * 4) : base_g;
    L.ao_bytes = all_pf_f16 ? std::max(T * HQ * 2, nmax * HQ * 4) : base_ao;
    L.k_bytes  = base_k;
    L.v_bytes  = base_v;
    if (all_pf_f16 && gemm_nofuse) {
        const size_t qkvg_h = T * (2 * HQ + 2 * HK) * 2;
        const size_t ffn_h  = T * F * 2;
        const size_t emb_h  = T * E * 2;
        L.fg_bytes = std::max({qkvg_h, ffn_h, emb_h, nmax * F * 4, w4y_f_bytes});
    } else {
        L.fg_bytes = base_fg;
    }
    L.fu_bytes = all_pf_f16 ? std::max(T * F * 2, nmax * F * 4) : base_fu;

    L.q_off  = 0;
    L.g_off  = gl_align256(L.q_off + L.q_bytes);
    L.ao_off = gl_align256(L.g_off + L.g_bytes);
    L.k_off  = gl_align256(L.ao_off + L.ao_bytes);
    L.v_off  = gl_align256(L.k_off + L.k_bytes);
    const size_t attn_end = gl_align256(L.v_off + L.v_bytes);
    L.arena_bytes = std::max(gl_align256(L.fu_bytes), attn_end);
    L.q8_bytes = std::max(T * gl_q8_row_bytes((int64_t) E), nmax * q8_max);
    L.total_bytes = gl_align256(L.fg_bytes) + L.arena_bytes + gl_align256(L.q8_bytes);
    return L;
}

// Verify that all Attention buffers inside the phase arena are 256B-aligned, strictly non-overlapping, and within arena_bytes.
inline bool gl_scratch_layout_valid(const GlScratchLayout & L) {
    if (!L.aliased) return L.total_bytes == L.baseline_bytes;
    struct Span { size_t lo, hi; };
    const Span attn[5] = {
        {L.q_off, L.q_off + L.q_bytes}, {L.g_off, L.g_off + L.g_bytes}, {L.ao_off, L.ao_off + L.ao_bytes},
        {L.k_off, L.k_off + L.k_bytes}, {L.v_off, L.v_off + L.v_bytes}
    };
    for (int i = 0; i < 5; ++i) {
        if ((attn[i].lo & 255u) != 0 || attn[i].hi > L.arena_bytes) return false;
        for (int j = i + 1; j < 5; ++j)
            if (attn[i].lo < attn[j].hi && attn[j].lo < attn[i].hi) return false;
    }
    return L.fu_bytes <= L.arena_bytes;
}

// Unified accurate VRAM estimator for Glimmer internal planners (auto-shrink T_, host_layers_, kv_pool_pages_).
struct GlVramBudgetInput {
    size_t E = 6656, F = 19968, HQ = 4096, HK = 256;
    int n_layer = 52, n_swa_layers = 39, n_swa = 2048;
    int n_ctx = 4096, n_slots = 1, T = 1024, nmax = 24;
    size_t v_loc = 202048;
    int nchmax = 128;
    bool has_lm = true;
    bool swa_q8 = false;
    bool lowbit = false;
    size_t gkv_k_row_bytes = 512, gkv_v_row_bytes = 512;   // global layer K/V bytes per token (all kv heads on this rank)
    bool kv_paged = false;
    size_t kv_pool_pages = 0;                              // 0 = exclude global KV (for kv_pool_pages_ sizing) or use linear n_ctx
    bool include_global_kv = true;
    bool attn_fa_active = true;                            // FlashAttention-2 active -> att_budget_ = 0 & lazy blas_ = 0
    size_t att_budget_fallback = (size_t) 256 << 20;
    bool all_pf_f16 = true;
    bool pf_fused = false;                                 // G9_GL_PF_FUSED=1 -> zero FP16 dequant weight slots
    bool gemm_1slot = false;
    bool gemm_nofuse = false;
    bool gemm_transient = false;
    bool scratch_alias = true;
    bool vram_tight = false;
    size_t w4y_max_bytes = 0;                              // gl_w4_rec_bytes(max(E, F, HQ), 16)
    size_t w4y_f_bytes = 0;                                // gl_w4_rec_bytes(F, 16)
};

struct GlVramBudget {
    size_t swa_kv_bytes = 0;
    size_t global_kv_bytes = 0;
    size_t lowbit_win_bytes = 0;
    size_t pass_buf_bytes = 0;
    size_t logits_part_bytes = 0;
    size_t gemm_slot_bytes = 0;
    size_t attn_fallback_bytes = 0;
    size_t runtime_spare_bytes = 0;
    size_t total_non_weight = 0;
};

inline GlVramBudget gl_estimate_vram_budget(const GlVramBudgetInput & in) {
    GlVramBudget b{};
    const size_t Tp = (size_t) ((in.T + 3) & ~3);
    const size_t W = (size_t) std::min(in.n_ctx, in.n_swa - 1 + in.T);
    const size_t n_global = (size_t) std::max(0, in.n_layer - in.n_swa_layers);
    const size_t n_kvh = in.HK / 128;
    const size_t swa_rb = in.swa_q8 ? (n_kvh * GL_SWA_Q8_ROW_BYTES) : (in.HK * 2);
    b.swa_kv_bytes = (size_t) in.n_slots * (size_t) in.n_swa_layers * 2 * W * swa_rb;

    if (in.include_global_kv) {
        const size_t gkv_tok = n_global * (in.gkv_k_row_bytes + in.gkv_v_row_bytes);
        if (in.kv_paged) {
            const size_t pages = in.kv_pool_pages > 0 ? in.kv_pool_pages
                                                      : (size_t) ((in.n_ctx + GL_KV_PAGE_MASK) >> GL_KV_PAGE_SHIFT);
            b.global_kv_bytes = pages * (size_t) GL_KV_PAGE_SIZE * gkv_tok;
        } else {
            b.global_kv_bytes = (size_t) in.n_slots * (size_t) in.n_ctx * gkv_tok;
        }
    }
    if (in.lowbit) {
        constexpr size_t LB_ROWS_C = 8 + 96;
        b.lowbit_win_bytes = 2 * (size_t) in.n_slots * n_global * 2 * LB_ROWS_C * in.HK * 2 + 2 * (size_t) in.T * in.HK * 2;
    }

    const GlScratchLayout sl = gl_plan_scratch_layout(Tp, in.E, in.F, in.HQ, in.HK, (size_t) in.nmax,
                                                      in.w4y_f_bytes, in.all_pf_f16, in.gemm_nofuse, in.scratch_alias);
    b.pass_buf_bytes = Tp * 4 * in.E * 4 + sl.total_bytes + in.w4y_max_bytes;

    b.logits_part_bytes = (in.has_lm ? (size_t) in.nmax * in.v_loc * 4 : 0) +
                          (size_t) in.nmax * (in.HQ / 128) * (size_t) in.nchmax * 130 * 4;

    if (in.pf_fused && in.all_pf_f16) {
        b.gemm_slot_bytes = 0u;
    } else {
        const size_t big = in.gemm_nofuse
            ? std::max({(2 * in.HQ + 2 * in.HK) * in.E, in.F * in.E})
            : std::max({2 * in.F * in.E, (2 * in.HQ + 2 * in.HK) * in.E, in.F * in.E});
        const size_t slots = in.gemm_1slot ? 1u : 2u;
        const size_t gemm_act = in.gemm_transient ? 0u : (Tp * in.F * 2);
        b.gemm_slot_bytes = slots * big * 2 + gemm_act;
    }

    // FlashAttention-2 active -> zero att_budget_ and zero eager rocBLAS handle (-32 MiB)
    b.attn_fallback_bytes = in.attn_fa_active ? 0u : (in.att_budget_fallback + ((size_t) 32 << 20));
    b.runtime_spare_bytes = in.vram_tight ? ((size_t) 128 << 20) : ((size_t) 256 << 20);
    b.total_non_weight = b.swa_kv_bytes + b.global_kv_bytes + b.lowbit_win_bytes + b.pass_buf_bytes +
                         b.logits_part_bytes + b.gemm_slot_bytes + b.attn_fallback_bytes + b.runtime_spare_bytes;
    return b;
}

// Auto-shrink prefill chunk T_ (req -> 512 -> 256) when G9_PCHUNK is unset and free VRAM is tight.
inline int gl_auto_shrink_pchunk(int req_chunk, bool pchunk_explicit, size_t free_vram, size_t total_weight_bytes,
                                 const GlVramBudgetInput & base_in) {
    if (pchunk_explicit || req_chunk <= 256 || free_vram == 0) return req_chunk;
    const int cands[3] = {req_chunk, 512, 256};
    int best = req_chunk;
    for (int i = 0; i < 3; ++i) {
        const int c = cands[i];
        if (c > req_chunk || (i > 0 && c == cands[i - 1])) continue;
        GlVramBudgetInput in = base_in;
        in.T = c;
        const GlVramBudget b = gl_estimate_vram_budget(in);
        best = c;
        if (total_weight_bytes + b.total_non_weight <= free_vram) return c;
    }
    return best;
}

} // namespace g9

#ifndef G9_GL_TREE_HEADER_ONLY
#include "ckpt.h"
#include "config.h"
#include "dgraph.h"
#include "gguf_file.h"
#include "kv_arena.h"
#include "kv_rotor.h"
#include "model.h"
#include "gl_w4.h"

namespace g9 {

class Gemm;
struct GlTsGroup;
struct GlTsComm;
struct GlTsCommN;
struct GlGraphs;

// P2P all-reduce slot pointers for one sequence step (shared with fused DFlash-2 P2P kernels)
struct GlTsSlot {
    void * mine = nullptr;
    const void * other = nullptr;
    int * f_mine = nullptr;
    const int * f_other = nullptr;
    int * err = nullptr;
    unsigned long long limit = 0;
    int seq = 0;
};

// the columns of a decode_batch / verify_batch pass, a kernel argument (by value): column b's position, its ring's wrap (gl_row's
// base: one a slot, for all of its columns) and its slot. A slot's columns are neighbours, at consecutive positions. blk: the blocks
// of the attention's grid, first column | last << 8, each of one slot's columns only
struct GlBatchMeta {
    static constexpr int MAX = 16;
    int n, nblk, pos[MAX], ring[MAX], slot[MAX], blk[MAX];
};

struct GlimmerOptions {
    int n_ctx = 4096;          // a slot
    int prefill_chunk = 1024;  // tokens a prefill chunk (GEMM); G9_PCHUNK overrides
    int n_slots = 1;           // sequences (1 .. 8), each with its own KV cache
    KvQuantType kv_type = KvQuantType::F16;   // the global layers' K and V; G9_GL_KV=f16|q8_0|f16-q8_0|rotor4 overrides
};

bool glimmer_is_mat(const TensorInfo & t);   // the tensors Glimmer uploads as matrices (Weights::load is_mat)

class Glimmer {
public:
    static constexpr int NMAX = 24;   // columns a forward_n (wide verify)
    static constexpr int CMAX = 8;    // columns a matvec launch
    static constexpr int MAX_TAPS = 8;
    static constexpr int MAX_SLOTS = 8;
    static constexpr int BMAX = GlBatchMeta::MAX;   // columns a verify_batch, all slots together (k_gl_w4 reads the weights once for 16)

    Glimmer(const GGUFFile & f, const GlimmerConfig & c, const GlimmerOptions & o);
    ~Glimmer();

    const GlimmerConfig & cfg() const { return c_; }   // this rank's (half-width under the tensor split)
    const GlimmerConfig & cfg_full() const { return c0_; }
    int n_vocab() const { return c0_.n_vocab; }
    int n_embd() const { return c0_.n_embd; }
    int n_ctx() const { return o_.n_ctx; }
    int n_past() const { return n_past_; }
    int pchunk() const { return pm_; }
    int pf_min() const { return pf_min_; }
    bool pf_fused() const { return pf_fused_; }
    hipStream_t stream() const { return st_; }
    bool tsplit() const { return ranks_ > 1; }
    int n_ranks() const { return ranks_; }            // cards of the tensor split (1: one card)
    bool lm_split() const { return lm_split_; }
    int home_device() const { return dev_; }          // rank 0's card: the logits, taps and lm head live here
    int peer_device() const;                          // rank 1's card (-1 when not tensor-split)
    std::vector<int> peer_devices() const;            // the cards of ranks 1 .. n_ranks() - 1
    bool graphs_ok() const;                           // false: a split with two ranks on one card (or G9_COMM_HOST_SYNC), which has no decode graphs
    hipStream_t peer_stream() const;                  // rank 1's stream (null when not tensor-split)
    // the hooks of the two-card split of DFlash-2 (more ranks: it runs whole on the home card, through lm_head_raw)
    void ts_sum_rank(int rank, float * x, size_t n, hipStream_t s);   // P2P all-reduce using Glimmer's GlTsComm
    GlTsSlot ts_next_slot(int rank);                                  // reserve next P2P slot for fused DFlash-2 kernels
    void ts_exec(const std::function<void()> & f0, const std::function<void()> & f1);   // run f0 on rank 0, f1 on rank 1
    int64_t lm_local_vocab(int rank) const;
    int64_t lm_vocab_off(int rank) const;
    void lm_head_local(int rank, const float * d_h, const void * hq8, int n, float * d_out, int64_t ld, hipStream_t st);
    void lm_head_local_y(int rank, const uint32_t * ylg, int n, float * d_out, int64_t ld, hipStream_t st);
    bool lm_w4_ok() const { return all_w4_ && lm_ != nullptr; }
    const float * tap_buffer_rank(int rank) const;
    void set_tap_both(bool on);                       // capture taps on every rank (for tensor-split DFlash-2)
    void set_on_tap_rank(std::function<void(int rank, const float * rows, int n, int pos0)> fn);
    Gemm * gemm_ptr() { return gemm_.get(); }         // rank 0's prefill GEMM (on stream()); a drafter on this card may share it

    // ---- slots. What follows (state, checkpoints, decode, verify, prefill) is the active slot's
    int n_slots() const { return o_.n_slots; }
    int slot() const { return slot_; }
    void set_slot(int s);             // an uncommitted forward_n is dropped
    int n_past_of(int slot) const { return slot == slot_ ? n_past_ : ss_[(size_t) slot].n_past; }
    int min_rewind_of(int slot) const { const int sb = slot == slot_ ? sbase_ : ss_[(size_t) slot].sbase; return sb > 0 ? sb + c_.n_swa - 1 : 0; }
    // a prefix from another slot (g9-server: G9_GL_PREFIX_SHARE). The active slot becomes slot `from` as that one would be
    // after set_n_past(n): rows [0, n) of its global layers, its sliding-window rings (and low-bit fp16 windows when lowbit())
    // with their base, copied on each card on its own stream. `from` itself is not changed. rings = false: the global layers'
    // rows only, n_past() and the rings stay (the caller then restores a checkpoint at n: set_restored). Throws when n is past
    // from's length, or below min_rewind_of(from) when rings is true.
    void copy_seq(int from, int n, bool rings = true);
    // one token for each of nb (1 .. n_slots) different slots, committed: slots[b]'s logits are row b (logits_n, argmax_rows,
    // topk_rows), the bits decode(toks[b]) in that slot gives. Taps only with nb 1. The active slot stays the active one.
    void decode_batch(const int * slots, const int32_t * toks, int nb);
    bool batch_one_pass() const { return batch1_; }   // false: these settings or weights make it a decode() a slot (the same logits)
    // speculative verify of ns (1 .. n_slots) different slots in one pass: n[b] >= 1 tokens of slots[b] at its own length, all of them one
    // after the other in toks (BMAX at most in all), not committed. The rows of logits_n, argmax_rows and topk_rows are in the order of
    // toks, each the bits forward_n (so decode) in that slot gives. taps: also the drafter's feature rows, in tap_buffer() in that order
    // (no on_tap call; none where batch_one_pass() is false). commit_batch(a): slots[b] keeps the first a[b] (0 .. n[b]) of its tokens;
    // to be called before any other pass, set_slot or rewind, which drop the verify. The active slot stays the active one.
    void verify_batch(const int * slots, const int * n, const int32_t * toks, int ns, bool taps = false);
    void commit_batch(const int * a);

    void reset();                     // empty sequence
    void set_n_past(int n);           // rewind (or confirm) to n tokens; throws below min_rewind()
    int min_rewind() const;           // the shortest prefix whose sliding-window rows are all still held (0: any)
    // the longest prefix <= want this state can go back to without throwing: want itself when want >= min_rewind() (or 0),
    // else 0 (reset: the sliding-window rows of shorter prefixes are gone). A server's prefix reuse calls set_n_past on it.
    int rewind_floor(int want) const { return want <= 0 ? 0 : want >= min_rewind() ? want : 0; }
    int swa_base() const { return sbase_; }   // the oldest position the sliding-window rings hold
    int swa_rows() const { return W_; }
    KvQuantType kv_type() const { return kvq_; }   // of the global layers' rows
    bool swa_q8() const { return swa_q8_; }        // G9_GL_SWA_KV=q8_0
    int host_layers() const { return host_layers_; }
    size_t host_ffn_bytes() const { return host_ffn_bytes_; }
    bool host_prefetch() const { return pf_plan_.active; }
    int host_prefetch_slots() const { return pf_plan_.n_slots; }

    // ---- live GPU paged CoW global KV (G9_GL_KV_PAGED=1, 64-token pages via KvBlockArena)
    bool kv_paged() const { return kv_paged_; }
    size_t kv_pool_pages() const { return kv_pool_pages_; }
    int paged_match_prefix(int slot, const int32_t * tokens, int n);
    void paged_commit_tokens(int slot, const int32_t * tokens, int n_start, int n_count);
    bool paged_fork_slot(int dst_slot, int src_slot);
    GlPagedStats paged_stats() const;

    // ---- checkpoints (ckpt.h) of a state at n_past(): what a rewind cannot get back, the sliding-window rings. rank 0: this
    // card's; 1: those of ALL the other cards, one after the other, each region with its stream (empty without a tensor split)
    // (with low-bit global rows also their fp16 window). seq_regions(1, n) may be copied on peer_stream() alone (ConvArchive):
    // it drains the streams of the ranks past 1, and the runtime orders a copy of another card's memory with the stream given.
    std::vector<StateRegion> state_regions(int rank) const;
    std::vector<StateRegion> seq_regions(int rank, int n) const;   // rows [0, n) of the global layers' K and V (chat resume)
    void set_restored(int n);         // the rings hold a checkpoint taken at length n again, the global layers rows [0, n)

    // ---- decode graphs: off / on for this object (tests, A/B in one process); captured graphs stay
    void set_graphs(bool on);
    void graph_stats(int & captured, int64_t & replayed) const;   // this rank's

    // ---- decode: one token at n_past; returns its device logits (home card; n_vocab floats), n_past + 1
    const float * decode(int32_t token);
    const float * step_embd(const float * embd);   // one input row (host, n_embd floats) instead of a token

    // ---- speculative verify: n (1 .. NMAX) tokens at n_past .. n_past + n - 1, not committed (KV rows written for
    // all n). logits_n(i): token i's device logits. commit(a): keep the first a (0 .. n) of them.
    void forward_n(const int32_t * toks, int n);
    void forward_n_embd(const float * rows, int n);
    void commit(int a);
    const float * logits_n(int i) const;

    // ---- token-tree speculative verify (G9_GL_TREE=1; 1 .. 16 nodes, node 0 = root pending token at pos0):
    // RoPE uses pos0 + depth[col], intra-block attention masks (col_q, col_k) with (tree.mask[col_q] >> col_k) & 1.
    // commit_tree compacts global KV, SWA rings, low-bit fp16 windows, and taps across all G9_TSPLIT ranks
    // from accepted_nodes[0..n_acc-1] into contiguous slots [pos0 .. pos0 + n_acc - 1] and advances n_past_.
    void verify_tree(const GlTreeSpec & tree, int pos0 = -1);
    void commit_tree(const GlTreeSpec & tree, const int * accepted_nodes, int n_acc, int pos0 = -1);

    // ---- prefill: n tokens at n_past .., committed, in chunks of pchunk() (fewer than G9_PF_MIN (25) tokens: forward_n's
    // matvecs). all_logits (host, n x n_vocab floats, optional): every token's logits. Returns the last token's device logits.
    const float * prefill(const int32_t * toks, int n, float * all_logits = nullptr);
    const float * prefill_embd(const float * rows, int n, float * all_logits = nullptr);   // host rows [n][n_embd]
    void embed_host(const int32_t * toks, int n, float * out) const;   // token_embd rows (host) [n][n_embd]

    // ---- logits on the host (synchronous)
    void logits_to_host(float * out) const { row_to_host(logits_n(0), out); }   // the last decode / row 0 of a forward_n
    void row_to_host(const float * row, float * out) const;
    void argmax_rows(int n, int32_t * ids);                 // rows 0 .. n - 1 of the last pass (lowest id among equal maxima)
    void topk_to_host(int K, int32_t * ids, float * vals);  // row 0, K <= 64, largest first (ties: lower id)
    void topk_rows(const float * src, int nrows, int K, int32_t * ids, float * vals);   // device rows n_vocab apart

    // ---- the raw lm head (rank 0, the home card): out[r][v] = output.weight . h[r] for r < n, v < n_vocab, WITHOUT the
    // logit scale and softcap (DFlash2Target::lm_head: the drafter applies its own). h: n rows of n_embd floats on the home
    // card (already output-normed); hq8: the same rows as q8_1 (n_embd / 32 blocks a row) or null (quantised here, own
    // scratch: the pass buffers are untouched); ld: floats between out rows (n_vocab when 0); st: null = stream().
    void lm_head_raw(const float * d_h, int n, float * d_out) { lm_head_raw(d_h, nullptr, n, d_out, 0, nullptr); }
    void lm_head_raw(const float * d_h, const void * hq8, int n, float * d_out, int64_t ld, hipStream_t st);

    // ---- DFlash2 feature taps (phase 2)
    void set_tap_layers(std::vector<int> layers);           // <= MAX_TAPS layer indices (input of each), in drafter order
    void set_tap_enabled(bool on);                          // false: skip tap copies & on_tap (e.g. prefill chunks past drafter window)
    const std::vector<int> & tap_layers() const { return taps_; }
    const float * tap_buffer() const;                       // home card, [tap_rows()][n_taps * n_embd] of the last pass
    int tap_rows() const { return tap_n_; }
    int tap_pos0() const { return tap_p0_; }                // position of tap row 0
    // after each pass is queued on stream(): (device rows, rows, first position). Stream-ordered: read them on stream().
    std::function<void(const float * rows, int n, int pos0)> on_tap;
    // per-rank tap callback (invoked on rank 0 and, when set_tap_both(true), on rank 1 concurrently on each rank's thread)
    std::function<void(int rank, const float * rows, int n, int pos0)> on_tap_rank;

private:
    struct RankArg { GlTsComm * comm; GlTsCommN * commn; int rank, n, dev; size_t kv_pool_pages = 0; int prefill_chunk = 0; };
    struct GlPtrView { void * p = nullptr; size_t n = 0; template <class T> T * as() const { return (T *) p; } };
    Glimmer(const GGUFFile & f, const GlimmerConfig & c, const GlimmerOptions & o, const RankArg * peer_of);
    void * ensure_blas();
    template <class F> auto ts_run(F f);
    template <class F> void ts_each(F f);     // f(rank, its object) on every rank's thread
    const Glimmer & at(int rank) const;       // rank's object
    void load_ffn(const std::function<V4Layout(const TensorInfo &)> & layout_fn);
    void load_host_ffn(const std::function<V4Layout(const TensorInfo &)> & layout_fn,
                       const std::function<TensorSlice(const TensorInfo &)> & cut, bool ff_own, int parts);
    bool ts_fan() const;
    void ts_sum(float * x, size_t n);
    void ts_sum_h(const void * x_in, float * out, size_t n);

    // the pass: nt rows of input embeddings (host) at n_past_ .., n_past_ unchanged; lm: which rows get logits (0 none,
    // 1 the last into row 0, 2 all; host: copied there too). pf_gemm: prefill chunk >= pf_min_ uses GEMM even when nt <= NMAX.
    const float * pass(const float * rows, int nt, int lm, float * host, bool pf_gemm = false);
    const float * pass_head(int nt, int lm, float * host, bool w4y_ready);
    const float * prefill_any(const int32_t * toks, const float * rows, int n, float * all_logits);
    void upload_rows(const float * rows, int nt);
    void layer(int il, int nt, int p0, bool gemm, bool pf_f16, bool w4y_direct);   // gemm: the matmuls through gemm_ (pf_f16: fused fp16 prefill path)
    void attn_dec(int il, int nt, int p0, bool w4y_direct);    // nt <= NMAX: split-K attention (decode / verify)
    void attn_comb(int r, int nt, int nch, bool w4y_direct);   // part_'s chunks, gated: ao_ (q8_) from row r on, or w4y_
    void attn_pf(int il, int nt, int p0);     // prefill chunk: K-tiled online-softmax rocBLAS
    void attn_pf_h(int il, int nt, int p0, const void * q_scaled, const void * fg_gate, int64_t fg_stride, int64_t gate_off, void * ao_h);
    void mv(const DevMat & W, const float * x, const void * xq, float * out, int nt);   // xq: x's q8_1 (null: quantise x)
    // k_gl_w4 (gl_w4.h: gl_w4_mv, one launch for up to 4 Q4_K matrices on the same q8_1 rows) for this Q4_K product of nt columns
    bool use_w4(const DevMat & W, int nt) const { return w4min_ > 0 && nt >= w4min_ && gl_w4_ok(W); }
    void tap(int il, int nt);
    void swa_ring(int p0, int nt);            // before a pass: its window is held; where the ring wraps (ring_), what it still holds after
    int swa_ring(int p0, int nt, int & sbase) const;
    void batch_pass(const int * slots, const int * n, const int32_t * toks, int ns, bool taps);   // decode_batch's and verify_batch's
    void batch_check(const char * what, const int * slots, const int * n, int ns) const;          // n null: a column each
    int bat_nch(const GlBatchMeta & m, int swa) const;   // key chunks of its blocks' grid
    int dec_nch(int nt, int p0, int swa) const;   // key chunks of k_gl_attn / k_gl_attn_v2 for these columns
    int dec_nch_tree(int nt, int p0, int swa) const;   // key chunks of a token-tree verify pass
    // glimmer_graph.inc
    bool graph_begin(int nt, int lm, const float * host, bool gemm, bool w4y_direct);
    void graph_run(const std::function<void()> & body);
    bool graph_on() const;                    // a pass with a graph form is being launched or recorded
    DInt gd_p0(int p0) const;                 // the pass's first position / the ring's wrap, as such a pass's kernels take them
    DInt gd_sb() const;
    const DevMat & M(int il, const char * n) const;
    const float * V(int il, const char * n) const;

    const GGUFFile & f_;
    GlimmerConfig c0_, c_;
    GlimmerOptions o_;
    Weights w_;
    const TensorInfo * emb_ = nullptr;
    const DevMat * lm_ = nullptr;
    hipStream_t st_ = nullptr;
    std::unique_ptr<Gemm> gemm_;
    void * blas_ = nullptr;                   // rocblas_handle (prefill attention)
    int n_past_ = 0, last_n_ = 0, pm_ = 512, pf_min_ = 25;
    // tensor split: rank 0 owns ts_ (the comm, the other ranks' objects, their workers); on every rank comm_ (two cards) or commn_ (more) is set
    std::unique_ptr<GlTsGroup> ts_;
    GlTsComm * comm_ = nullptr;
    GlTsCommN * commn_ = nullptr;
    DevBuf dseq_;                             // commn_: the all-reduce count before a graph's pass, on this card
    int rank_ = 0, ranks_ = 1, dev_ = 0;
    int ff_min_ = 0;                          // the narrowest rank's FFN width: what the ranks decide alike goes by it
    DevBuf ffn_;                              // the FFN matrices when n_ff does not divide evenly (load_ffn)
    void * ffn_host_ = nullptr;               // pinned mapped host slab for G9_GL_HOST_LAYERS (freed with hipHostFree)
    int host_layers_ = 0;                     // trailing layers whose FFN matrices live in pinned GTT
    size_t host_ffn_bytes_ = 0;
    struct HostLayerInfo {
        size_t host_off = 0;                  // contiguous layer start byte offset in ffn_host_
        size_t bytes = 0;                     // total contiguous bytes (gate + up + down + alignment/slack)
        size_t rel[3] = {};                   // relative byte offsets for {gate, up, down}
        V4Layout L[3] = {};
    };
    std::vector<HostLayerInfo> host_layer_info_;      // [host_layers_] for layers [n_layer - host_layers_, n_layer)
    GlHostPrefetchPlan pf_plan_{};
    hipStream_t copy_st_ = nullptr;
    DevBuf pf_slots_[2];                              // 1 or 2 HBM2 staging buffers
    hipEvent_t pf_ready_ev_[2] = {};                  // copy_st_ -> st_
    hipEvent_t pf_done_ev_[2] = {};                   // st_ -> copy_st_
    std::vector<std::array<DevMat, 3>> pf_mats_;      // persistent staged DevMats [host_layers_][gate,up,down]
    void prefetch_enqueue(int il);
    bool lm_split_ = false;
    int64_t v_loc_ = 0, v_off_ = 0;           // this rank's lm_head rows (n_vocab / n_ranks() under lm_split_) and vocab offset

    // KV: per layer K, V, the slots' one after the other; SWA layers a ring of W_ rows (or shared global physical page pool when kv_paged_)
    std::vector<DevBuf> kc_, vc_;
    bool swa_q8_ = false;                     // G9_GL_SWA_KV=q8_0: 39 SWA layers in symmetric q8_0 (136 B/head/tok)
    bool kv_paged_ = false;                   // G9_GL_KV_PAGED=1: paged 64-token global KV via KvBlockArena
    size_t kv_pool_pages_ = 0;
    int max_pages_per_slot_ = 0;
    KvBlockArena arena_;
    DevBuf d_page_tbl_;                       // [n_slots][max_pages_per_slot_] int32_t physical page IDs
    int32_t * pin_ptbl_ = nullptr;            // pinned host mirror [n_slots][max_pages_per_slot_]
    hipEvent_t ptbl_ev_ = nullptr;
    struct PagedSlotMeta {
        std::vector<uint64_t> page_hashes;    // chained hashes of committed full 64-token pages 0..k-1
        int32_t tail_toks[GL_KV_PAGE_SIZE] = {};
        int tail_len = 0;
        int dirty_lo = INT_MAX, dirty_hi = 0;
    };
    std::vector<PagedSlotMeta> paged_meta_;
    uint64_t paged_lru_hits_ = 0;
    uint64_t paged_cow_copies_ = 0;
    int32_t * d_page_tbl_of(int s) const {
        return kv_paged_ ? (d_page_tbl_.as<int32_t>() + (size_t) s * (size_t) max_pages_per_slot_) : nullptr;
    }
    void paged_mark_dirty(int s, int lp_lo, int lp_hi);
    void paged_sync_ptbl(int s);
    void paged_copy_phys_page(int32_t old_phys, int32_t new_phys);
    void paged_prepare_write(int s, int p0, int nt);
    void paged_rollback(int s, int n_tokens);
    int64_t kv_slot(int il) const { return (int64_t) (c_.is_swa[il] ? W_ : o_.n_ctx) * kvrow_; }   // halves a slot (fp16 rows)
    size_t k_row_bytes(int il) const {
        return (size_t) c_.n_head_kv * (c_.is_swa[il] && swa_q8_ ? gl_swa_q8_row_bytes(c_.head_dim)
            : kv_rotor_row_bytes(lowbit(il) ? kv_rotor_k_type(kvq_) : KvQuantType::F16, c_.head_dim));
    }
    size_t v_row_bytes(int il) const {
        return (size_t) c_.n_head_kv * (c_.is_swa[il] && swa_q8_ ? gl_swa_q8_row_bytes(c_.head_dim)
            : kv_rotor_row_bytes(lowbit(il) ? kv_rotor_v_type(kvq_) : KvQuantType::F16, c_.head_dim));
    }
    size_t k_bytes(int il) const { return (size_t) (c_.is_swa[il] ? W_ : o_.n_ctx) * k_row_bytes(il); }   // a slot
    size_t v_bytes(int il) const { return (size_t) (c_.is_swa[il] ? W_ : o_.n_ctx) * v_row_bytes(il); }
    void * Kc(int il) const { return (kv_paged_ && !c_.is_swa[il]) ? kc_[il].p : (void *) (kc_[il].as<char>() + slot_ * k_bytes(il)); }
    void * Vc(int il) const { return (kv_paged_ && !c_.is_swa[il]) ? vc_[il].p : (void *) (vc_[il].as<char>() + slot_ * v_bytes(il)); }
    // low-bit rows in the global layers (kvq_)
    KvQuantType kvq_ = KvQuantType::F16;
    bool lowbit() const { return kvq_ != KvQuantType::F16; }
    bool lowbit(int il) const { return lowbit() && !c_.is_swa[il]; }
    // a slot's fp16 window: its ring has the positions from base on; its copy (lbs_) those of [cb, cn)
    struct LbWin { int base = 0, cb = 0, cn = 0; };
    LbWin win_;                               // the active slot's
    std::vector<int> lb_at_;                  // layer -> its place in a slot's window (-1)
    size_t lbw_slot_ = 0;                     // bytes of a slot's window: per global layer K, V [LB_ROWS][n_head_kv][128] halves
    DevBuf lbw_, lbs_;                        // the slots' windows; the copies, made when a prompt has been read
    DevBuf lbk_, lbv_;                        // a prefill chunk's K and V, rotated fp16
    DevBuf lbp_;                              // a graph's first position, for kv_rotor_store_f32
    KvRotorCache lb_cache(int il, int slot) const;
    void lb_window(int slot, int p0, int nt, LbWin & w);   // before a pass: the ring has what it reads
    void lb_keep();                           // after a prompt: the copy
    void attn_lb(int il, int nt, int p0, bool w4y_direct);   // attn_dec of such a layer, its rows stored first
    void attn_pf_lb(int il, int nt, int p0, int64_t fg_stride, int64_t gate_off);   // attn_pf_h
    struct SlotState { int n_past = 0, sbase = 0; LbWin win; };
    std::vector<SlotState> ss_;               // the slots' (the active one's are n_past_, sbase_, win_)
    int slot_ = 0;
    GlBatchMeta bat_ = {}, bat_lb_ = {};      // n > 0: a pass of several slots is being launched; its low-bit layers' (other blocks)
    GlTreeMeta tree_ = {};                    // n > 0: a token-tree verify_tree pass is being launched (n <= 16)
    bool bat_tap_ = false;                    // ... with taps
    int vb_ns_ = 0, vb_slot_[MAX_SLOTS] = {}, vb_n_[MAX_SLOTS] = {};   // the verify_batch that waits for its commit (0: none)
    int W_ = 0, sbase_ = 0;                   // sbase_: the oldest position the rings hold
    int ring_ = 0;                            // this pass's wrap (gl_row's base)
    std::unique_ptr<GlGraphs> gg_;
    bool gr_on_ = true, rec_ok_ = true;
    int64_t kvrow_ = 0;                       // halves a KV row (n_head_kv * head_dim)

    // pass buffers, T_ rows
    int T_ = 0;
    DevBuf xres_[2], xn_, t_, q8_, logits_, part_;
    DevBuf scratch_own_[7];                   // owns {q, g, ao, k, v, fg, fu} (unaliased) or {fg, phase_arena} (aliased)
    GlPtrView q_, k_, v_, g_, ao_, fg_, fu_;
    bool gemm_nofuse_ = false, scratch_alias_ = true, all_pf_f16_ = false;
    int nchmax_ = 128;                        // split-K attention: chunks a token at most (G9_GL_NCH); part_ has room for these
    int nch2_ = 128;                          // k_gl_attn_v2's (<= nchmax_)
    bool attn_v2_ = false;                    // G9_GL_ATTN_V2: decode / verify attention through k_gl_attn_v2
    int cur_ = 0;
    float * pin_ = nullptr;                   // pinned input rows (T_ x n_embd)
    hipEvent_t pin_ev_ = nullptr;
    DevBuf as_, ap_, aq_, ao2_;               // prefill attention scratch
    DevBuf swa_dk_, swa_dv_;                  // rocBLAS prefill fallback: tile dequant scratch for G9_GL_SWA_KV=q8_0
    DevBuf ml_, ao_acc_, tile_w_;             // K-tiled online softmax scratch
    size_t att_budget_ = 0;
    int attn_bk_ = 1024;                      // G9_GL_ATTN_BK: key tile size for prefill attention
    bool attn_f16_ = true, pf_f16_ = true, pf_fused_ = false, attn_dec_f16_ = true, attn_fa_ = true;
    DevBuf lmq8_;                             // lm_head_raw: q8_1 rows of its input
    int lmq8_rows_ = 0;
    DevBuf lmraw_;                            // lm_head_raw on a rank past 0: its part of the logits (never clobbers logits_)
    bool lm_p2p_ = false;                     // rank > 0: bidirectional P2P with rank 0 (else lm_head_raw stages via host RAM)
    void * lmq8_h_ = nullptr;                 // rank 0 pinned staging for lm_head_raw input when any peer lacks P2P
    size_t lmq8_h_cap_ = 0;
    float * lmraw_h_ = nullptr;               // rank > 0 pinned staging for lm_head_raw logits when lacking P2P
    size_t lmraw_h_cap_ = 0;
    DevBuf w4y_, lmw4y_;                      // k_gl_w4 activations: the passes', lm_head_raw's (its own stream)
    DevBuf rope_inv_;                         // precomputed RoPE inv_freq [2][HD/2] (0: global, 1: swa)
    int w4min_ = 1, vgemm_ = 0;               // G9_GL_W4, G9_GL_VERIFY_GEMM
    bool batch1_ = false;                     // decode_batch in one pass (both ranks alike)
    bool all_w4_ = false;                     // every layer matrix (and lm_head on rank 0) supports k_gl_w4
    DevBuf amax_, amax_val_, tkv_, tki_;      // argmax / top-k scratch
    int * amax_h_ = nullptr;                  // pinned
    float * amax_val_h_ = nullptr;
    float * tkv_h_ = nullptr;                 // pinned top-k readback (NMAX x 64)
    int32_t * tki_h_ = nullptr;
    int tk_nb_ = 0;
    // taps
    std::vector<int> taps_;
    std::vector<int> tap_of_;                 // layer -> tap index (-1)
    DevBuf tapb_;
    int tap_n_ = 0, tap_p0_ = 0;
    bool tap_on_ = true, tap_both_ = false;
    void topk_local(const float * src, int nrows, int K, int32_t * ids, float * vals);
    void argmax_local(int n, int32_t * ids, float * vals);
};

} // namespace g9
#endif // !G9_GL_TREE_HEADER_ONLY
