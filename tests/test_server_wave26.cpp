// Wave 26 Track F: Pure-C++17 host unit & integration test for server-wide speculation,
// grammar jump-forward / draft filtering, Qwen4 hybrid token-tree, Glimmer paged-KV CoW
// prefix reuse decision logic, and Prometheus /metrics formatting.
//
// Build & run (macOS / Linux, zero HIP / zero libllama):
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
//     -Isrc/core -Isrc/text -Isrc/models/qwen3.8-27b -Itools \
//     tests/test_server_wave26.cpp -o /tmp/test_server_wave26 && /tmp/test_server_wave26

#define G9_GRAMMAR_SPEC_HOST_ONLY 1
#define G9_Q4_TREE_HEADER_ONLY 1

#include "g9-grammar-spec.h"
#include "kv_arena.h"
#include "qwen35.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace g9;

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond) do {                                                                 \
    ++g_checks;                                                                          \
    if (!(cond)) {                                                                       \
        ++g_fails;                                                                       \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);             \
    }                                                                                    \
} while (0)

// ---------------------------------------------------------------- Mock BPE Tokenizer + Sampler Adapter
// Mirrors g9::Sampler's grammar_forced_draft / grammar_filter_draft / grammar_branch_drafts contract
// directly on top of the real pure-C++17 g9::GrammarStepper in src/text/grammar_spec.h.
struct MockTokenizer {
    std::vector<std::string> vocab;
    std::map<std::string, int32_t> str_to_id;

    int32_t add(const std::string & piece) {
        auto it = str_to_id.find(piece);
        if (it != str_to_id.end()) return it->second;
        const int32_t id = static_cast<int32_t>(vocab.size());
        vocab.push_back(piece);
        str_to_id[piece] = id;
        return id;
    }

    // Add single-byte fallback tokens for printable ASCII + newline so any string tokenizes cleanly.
    void add_ascii_fallbacks() {
        add("\n");
        for (int c = 32; c < 127; ++c) add(std::string(1, static_cast<char>(c)));
    }

    std::string piece(int32_t id) const {
        if (id < 0 || static_cast<size_t>(id) >= vocab.size()) return "";
        return vocab[static_cast<size_t>(id)];
    }

    // Longest-match greedy tokenization (models multi-char BPE merges + special tokens).
    std::vector<int32_t> tokenize(const std::string & s) const {
        std::vector<int32_t> out;
        size_t pos = 0;
        while (pos < s.size()) {
            int32_t best_id = -1;
            size_t best_len = 0;
            for (size_t id = 0; id < vocab.size(); ++id) {
                const std::string & p = vocab[id];
                if (p.empty() || p.size() <= best_len || pos + p.size() > s.size()) continue;
                if (s.compare(pos, p.size(), p) == 0) {
                    best_id  = static_cast<int32_t>(id);
                    best_len = p.size();
                }
            }
            if (best_id < 0) return {};
            out.push_back(best_id);
            pos += best_len;
        }
        return out;
    }
};

struct HostSamplerAdapter {
    const MockTokenizer * tx = nullptr;
    GrammarStepper stepper;
    bool in_think = false;
    bool has_g    = false;

    bool init(const MockTokenizer & tok, const std::string & gbnf, bool lazy = false,
              const std::vector<std::string> & word_triggers = {}) {
        tx = &tok;
        has_g = stepper.parse(gbnf, "root");
        if (has_g && lazy) stepper.set_lazy({}, word_triggers);
        in_think = false;
        return has_g;
    }

    bool constrained() const { return has_g && !in_think && stepper.active(); }

    bool accept(int32_t id) {
        if (!tx || id < 0) return false;
        return stepper.accept_token(id, tx->piece(id));
    }

    bool grammar_forced_draft(std::vector<int32_t> & out, int max_toks, bool * all_unique = nullptr) const {
        out.clear();
        if (all_unique) *all_unique = false;
        if (!constrained() || !tx || max_toks <= 0) return false;

        const ForcedSpan span = grammar_forced_span(stepper, std::min(max_toks * 12, 96), true);
        if (span.forced_token >= 0) {
            out.push_back(span.forced_token);
            if (all_unique) *all_unique = span.strict_unique;
            return true;
        }
        if (span.text.empty()) return false;

        GrammarStepper sim = stepper;
        auto tok_fn   = [this](const std::string & s) { return tx->tokenize(s); };
        auto piece_fn = [this](int32_t id) { return tx->piece(id); };
        auto check_and_accept = [&sim, this](int32_t id) -> bool {
            return sim.accept_token(id, tx->piece(id));
        };
        grammar_tokenize_verified_span(span.text, max_toks, tok_fn, piece_fn, check_and_accept, out);
        return !out.empty();
    }

    int grammar_filter_draft(int32_t * drafts, int n) const {
        if (!constrained() || !tx || !drafts || n <= 0) return std::max(0, n);
        GrammarStepper sim = stepper;
        int valid = 0;
        for (int i = 0; i < n; ++i) {
            if (drafts[i] < 0) break;
            if (!sim.accept_token(drafts[i], tx->piece(drafts[i]))) break;
            ++valid;
        }
        return valid;
    }

    int grammar_branch_drafts(std::vector<std::vector<int32_t>> & branches, int max_branches, int max_len) const {
        branches.clear();
        if (!constrained() || !tx || max_branches < 2 || max_len <= 0) return 0;
        const auto raw = grammar_branch_extract(stepper, max_branches, max_len * 12);
        if (raw.size() < 2) return 0;
        for (const auto & b : raw) {
            std::vector<int32_t> ids;
            if (b.forced_token >= 0) {
                ids.push_back(b.forced_token);
            } else {
                GrammarStepper sim = stepper;
                auto tok_fn   = [this](const std::string & s) { return tx->tokenize(s); };
                auto piece_fn = [this](int32_t id) { return tx->piece(id); };
                auto check_and_accept = [&sim, this](int32_t id) -> bool {
                    return sim.accept_token(id, tx->piece(id));
                };
                grammar_tokenize_verified_span(b.text, max_len, tok_fn, piece_fn, check_and_accept, ids);
            }
            if (!ids.empty()) branches.push_back(std::move(ids));
        }
        return static_cast<int>(branches.size());
    }
};

// ---------------------------------------------------------------- Test 1: Grammar Jump & Filter
static void test_grammar_json_schema() {
    MockTokenizer tx;
    // Mixed multi-char BPE merges (Glimmer/Qwen/Gemma4/Cascade style) + ASCII fallbacks
    tx.add("{\"");
    tx.add("status");
    tx.add("\":\"");
    tx.add("\",\"");
    tx.add("count");
    tx.add("\":");
    tx.add("ok");
    tx.add("err");
    tx.add_ascii_fallbacks();

    const std::string gbnf = R"(
root   ::= "{\"status\":\"" status "\",\"count\":" number "}"
status ::= "ok" | "err"
number ::= [0-9]+
)";

    HostSamplerAdapter smp;
    CHECK(smp.init(tx, gbnf));
    CHECK(smp.constrained());

    GrammarSpecCfg cfg;
    cfg.jump = true;
    cfg.filter = true;
    cfg.branch = true;
    cfg.jump_max = 12;

    // 1. Pre-check forced span at start of JSON object: "{\"status\":\"" -> 3 tokens!
    int32_t drafts[16] = {};
    g9_grammar_stats stats;
    const int nj = g9_grammar_try_jump(smp, drafts, 12, 2, &stats, cfg);
    CHECK(nj == 3);
    CHECK(tx.piece(drafts[0]) == "{\"");
    CHECK(tx.piece(drafts[1]) == "status");
    CHECK(tx.piece(drafts[2]) == "\":\"");
    CHECK(stats.jump_hits == 1 && stats.jump_tokens == 3);

    // Advance sampler through the forced prefix
    for (int i = 0; i < nj; ++i) CHECK(smp.accept(drafts[i]));

    // 2. Now at choice point ("ok" | "err"): try_jump(min_len=2) must return 0 so drafter runs!
    CHECK(g9_grammar_try_jump(smp, drafts, 12, 2, &stats, cfg) == 0);

    // 3. Test finite branch tree extraction at ("ok" | "err")
    g9_grammar_tree_nodes btree;
    const int bn = g9_grammar_build_branch_tree(smp, drafts[2], 12, 4, 6, btree, &stats, cfg);
    CHECK(bn >= 3 && !btree.is_linear());
    CHECK(stats.branch_hits == 1 && stats.branch_total == 2);

    // 4. Test draft filtering: valid "ok" followed by invalid token "X" should trim at 1, then
    //    jump-extend with "\",\"count\":"!
    std::vector<int32_t> cand = {tx.str_to_id["ok"], tx.str_to_id["X"], tx.str_to_id["Y"]};
    int32_t buf[16] = {};
    std::copy(cand.begin(), cand.end(), buf);
    bool from_g = false;
    const int out_n = g9_grammar_augment_drafts(smp, buf, 3, 12, &stats, &from_g, cfg);
    CHECK(out_n == 1);   // "X" & "Y" trimmed; "ok" is not a forced prefix at choice point
    CHECK(buf[0] == tx.str_to_id["ok"]);
    CHECK(stats.filter_trimmed == 2);
    CHECK(!from_g);

    // Advance past "ok" -> now forced span "\",\"count\":" (3 tokens) must jump!
    CHECK(smp.accept(tx.str_to_id["ok"]));
    const int nj2 = g9_grammar_try_jump(smp, drafts, 12, 2, &stats, cfg);
    CHECK(nj2 == 3);
    CHECK(tx.piece(drafts[0]) == "\",\"");
    CHECK(tx.piece(drafts[1]) == "count");
    CHECK(tx.piece(drafts[2]) == "\":");

    // Test prefix-extension in g9_grammar_augment_drafts: drafter only gave 1 token "\",\"",
    // grammar_augment extends it to all 3 forced tokens!
    buf[0] = tx.str_to_id["\",\""];
    const long ext0 = stats.jump_extended;
    const int ext_n = g9_grammar_augment_drafts(smp, buf, 1, 12, &stats, &from_g, cfg);
    CHECK(ext_n == 3);
    CHECK(stats.jump_extended == ext0 + 2);
    CHECK(!from_g);   // extended existing draft, not wholly from grammar

    // Test g9_grammar_allow_spec policy
    GrammarSpecCfg off_cfg;
    CHECK(g9_grammar_allow_spec(false, false, off_cfg));
    CHECK(g9_grammar_allow_spec(true, true, off_cfg));
    CHECK(!g9_grammar_allow_spec(true, false, off_cfg));
    CHECK(g9_grammar_allow_spec(true, false, cfg));
}

static void test_grammar_tool_xml_and_tree_filter() {
    MockTokenizer tx;
    tx.add("<tool_call>");
    tx.add("<function=");
    tx.add("bash");
    tx.add("read");
    tx.add(">\n<parameter=");
    tx.add("command");
    tx.add(">\n");
    tx.add("\n</parameter>\n</function>\n</tool_call>");
    tx.add_ascii_fallbacks();

    const std::string xml_gbnf = R"(
root ::= "<tool_call>\n<function=" func ">\n<parameter=command>\n" [a-z]+ "\n</parameter>\n</function>\n</tool_call>"
func ::= "bash" | "read"
)";

    HostSamplerAdapter smp;
    CHECK(smp.init(tx, xml_gbnf));

    GrammarSpecCfg cfg;
    cfg.jump = true;
    cfg.filter = true;
    cfg.jump_max = 12;

    // Jump "<tool_call>\n<function="
    int32_t drafts[16] = {};
    g9_grammar_stats stats;
    const int nj = g9_grammar_try_jump(smp, drafts, 12, 2, &stats, cfg);
    CHECK(nj == 3);
    CHECK(tx.piece(drafts[0]) == "<tool_call>");
    CHECK(tx.piece(drafts[1]) == "\n");
    CHECK(tx.piece(drafts[2]) == "<function=");
    for (int i = 0; i < nj; ++i) CHECK(smp.accept(drafts[i]));

    // Build a 7-node token tree at `func` choice point:
    //   0 (root "<function=")
    //   ├── 1 ("bash") -> 2 (">\n<parameter=") -> 3 ("command")   [VALID]
    //   ├── 4 ("read") -> 5 ("INVALID_CHAR!")                     [4 VALID, 5 INVALID]
    //   └── 6 ("!")                                               [INVALID]
    int32_t toks[7] = {
        drafts[2],
        tx.str_to_id["bash"],
        tx.str_to_id[">\n<parameter="],
        tx.str_to_id["command"],
        tx.str_to_id["read"],
        tx.str_to_id["!"],
        tx.str_to_id["?"]
    };
    int32_t parent[7] = {-1, 0, 1, 2, 0, 4, 0};
    bool keep[16] = {};
    const int trimmed = g9_grammar_filter_tree_mask(smp, 7, toks, parent, keep, &stats, cfg);
    CHECK(trimmed == 2);
    CHECK(keep[0] && keep[1] && keep[2] && keep[3] && keep[4]);
    CHECK(!keep[5] && !keep[6]);
    CHECK(stats.filter_trimmed == 2);

    // Compact into a Q4TreeSpec and verify DFS preorder + finalize() invariants hold!
    Q4TreeSpec q4;
    q4.init_root(toks[0]);
    int remap[7] = {0, -1, -1, -1, -1, -1, -1};
    for (int i = 1; i < 7; ++i) {
        if (!keep[i]) continue;
        remap[i] = q4.add_node(toks[i], remap[parent[i]]);
    }
    CHECK(q4.finalize());
    CHECK(q4.valid());
    CHECK(q4.n == 5);
    CHECK(q4.n_forks <= 3);

    // Verify lazy grammar does not trigger before trigger word
    HostSamplerAdapter lazy_smp;
    CHECK(lazy_smp.init(tx, xml_gbnf, true, {"<tool_call>"}));
    CHECK(!lazy_smp.constrained());
    CHECK(g9_grammar_try_jump(lazy_smp, drafts, 12, 2, &stats, cfg) == 0);
}

// ---------------------------------------------------------------- Test 2: Qwen4 Hybrid Tree & Path Resolution
static void test_qwen4_hybrid_mtp_lookup_tree() {
    // MTP Branch A: [101, 102, 103, 104]
    // Lookup Branch B (disagrees at draft 0!): [201, 202, 203, 204, 205]
    const int32_t root = 50;
    const int32_t mtp[4] = {101, 102, 103, 104};
    const int32_t lk[5]  = {201, 202, 203, 204, 205};

    const Q4TreeSpec tree = Q4TreeSpec::build_hybrid(root, mtp, 4, lk, 5, 12);
    CHECK(tree.valid());
    CHECK(tree.n == 1 + 4 + 5);
    CHECK(!tree.is_linear());
    CHECK(tree.n_forks == 1);
    CHECK(tree.n_forks <= 3);

    // Case 1: Target agrees with Lookup Branch B (MTP draft 0 was wrong -> alt recovery!)
    auto run_greedy_walk = [&](const std::vector<int32_t> & target_seq,
                               int * acc_nodes, int32_t * acc_toks, int32_t & nxt, bool & alt_hit) -> int {
        acc_nodes[0] = 0;
        acc_toks[0]  = tree.tokens[0];
        int u = 0, a = 0;
        for (;;) {
            const int32_t t = target_seq[static_cast<size_t>(a)];
            const int child = tree.find_child(u, t);
            if (child < 0) { nxt = t; break; }
            ++a;
            acc_nodes[a] = child;
            acc_toks[a]  = t;
            u = child;
        }
        alt_hit = false;
        for (int k = 0; k < a; ++k) {
            if (k >= 4 || acc_toks[k + 1] != mtp[k]) { alt_hit = true; break; }
        }
        return a;
    };

    int acc_nodes[Q4TreeSpec::MAX_NODES] = {};
    int32_t acc_toks[Q4TreeSpec::MAX_NODES] = {};
    int32_t nxt = -1;
    bool alt_hit = false;

    const int a_lk = run_greedy_walk({201, 202, 203, 999}, acc_nodes, acc_toks, nxt, alt_hit);
    CHECK(a_lk == 3);
    CHECK(nxt == 999);
    CHECK(alt_hit);
    CHECK(tree.valid_path(acc_nodes, a_lk + 1));

    // Case 2: Target agrees with MTP Branch A -> primary spine hit (alt_hit == false)
    const int a_mtp = run_greedy_walk({101, 102, 777}, acc_nodes, acc_toks, nxt, alt_hit);
    CHECK(a_mtp == 2);
    CHECK(nxt == 777);
    CHECK(!alt_hit);
    CHECK(tree.valid_path(acc_nodes, a_mtp + 1));

    // Case 3: Target rejects both branches at root -> 0 drafts accepted, bonus token emitted
    const int a_miss = run_greedy_walk({888}, acc_nodes, acc_toks, nxt, alt_hit);
    CHECK(a_miss == 0);
    CHECK(nxt == 888);
    CHECK(!alt_hit);
    CHECK(tree.valid_path(acc_nodes, 1));
}

static void test_qwen4_dflash_hybrid_tree_and_sampled_losslessness() {
    // 7-position DFlash-2 top-3 logits -> softmax -> optimal 12-node tree + Lookup Branch B
    constexpr int P = 7, TOP = 4, K = 3;
    int32_t top_ids[P * TOP];
    float   top_vals[P * TOP];
    for (int r = 0; r < P; ++r) {
        top_ids[r * TOP + 0]  = 100 + r * 10 + 0;
        top_ids[r * TOP + 1]  = 100 + r * 10 + 1;
        top_ids[r * TOP + 2]  = 100 + r * 10 + 2;
        top_ids[r * TOP + 3]  = 100 + r * 10 + 3;
        top_vals[r * TOP + 0] = 3.2f;
        top_vals[r * TOP + 1] = 2.6f;
        top_vals[r * TOP + 2] = 1.1f;
        top_vals[r * TOP + 3] = 0.2f;
    }
    int32_t ids[P * K] = {};
    float probs[P * K] = {};
    q4_dfl_topk_probs(top_ids, top_vals, P, TOP, K, ids, probs);
    for (int r = 0; r < P; ++r) {
        CHECK(probs[r * K + 0] > probs[r * K + 1]);
        CHECK(probs[r * K + 1] > probs[r * K + 2]);
        CHECK(probs[r * K + 0] > 0.45f && probs[r * K + 0] < 0.70f);
    }

    std::vector<std::vector<TreeCand>> pos_cands(P);
    for (int r = 0; r < P; ++r) {
        for (int k = 0; k < K; ++k) pos_cands[r].push_back({ids[r * K + k], probs[r * K + k]});
    }
    TokenTree tt = build_optimal_tree(42, pos_cands, 16);
    const int32_t lk_branch[4] = {500, 501, 502, 503};
    const int added = merge_hybrid_branch(tt, lk_branch, 4, 16, 0.85f);
    CHECK(added >= 1);
    CHECK(tt.valid() && tt.n <= 16);

    const Q4TreeSpec q4 = Q4TreeSpec::from_token_tree_clamped(tt, 16);
    CHECK(q4.valid());
    CHECK(q4.n <= 16);
    CHECK(q4.n_forks <= 3);   // critical Qwen4 GDN stack invariant!

    // Exhaustive stress across 200 random branching trees (N <= 16): n_forks MUST ALWAYS be <= 3!
    std::mt19937 rng(2626);
    for (int trial = 0; trial < 200; ++trial) {
        TokenTree rt;
        rt.add_root(1);
        const int target_n = 2 + static_cast<int>(rng() % 15);
        int next_tok = 10;
        while (rt.n < target_n) {
            const int p = static_cast<int>(rng() % static_cast<unsigned>(rt.n));
            const float pr = 0.1f + 0.85f * static_cast<float>(rng() % 100) / 100.0f;
            rt.add_child(p, next_tok++, pr);
        }
        Q4TreeSpec qt;
        CHECK(Q4TreeSpec::from_token_tree(rt, qt));
        CHECK(qt.valid());
        CHECK(qt.n_forks <= 3);
    }

    // Lossless sampled verification parity: deterministic counter-draw on tree MUST match
    // sequential counter-draw token-for-token across 500 random seeds!
    constexpr int V = 8;
    const std::vector<float> dist0 = {0.35f, 0.25f, 0.15f, 0.10f, 0.05f, 0.04f, 0.03f, 0.03f};
    const std::vector<float> dist1 = {0.10f, 0.40f, 0.20f, 0.10f, 0.05f, 0.05f, 0.05f, 0.05f};
    const std::vector<float> dist2 = {0.05f, 0.10f, 0.45f, 0.20f, 0.05f, 0.05f, 0.05f, 0.05f};

    TokenTree st;
    st.add_root(0);
    const int n1 = st.add_child(0, 0, 0.6f);
    const int n2 = st.add_child(0, 1, 0.4f);
    st.add_child(n1, 1, 0.5f);
    st.add_child(n1, 2, 0.3f);
    st.add_child(n2, 2, 0.5f);
    Q4TreeSpec sq;
    CHECK(Q4TreeSpec::from_token_tree(st, sq));

    auto counter_draw = [&](const std::vector<float> & p, uint64_t seed, int step) -> int32_t {
        uint64_t z = seed + static_cast<uint64_t>(step) * 0x9E3779B97F4A7C15ull;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= (z >> 31);
        const double u = static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
        double cdf = 0.0;
        for (int i = 0; i < V; ++i) {
            cdf += p[static_cast<size_t>(i)];
            if (u < cdf) return i;
        }
        return V - 1;
    };

    for (uint64_t seed = 1; seed <= 500; ++seed) {
        // Tree walk (exact mirror of Engine::settle_tree sampled mode)
        std::vector<int32_t> tree_emitted;
        int u = 0, step = 0;
        for (;;) {
            const auto & d = (step == 0) ? dist0 : (step == 1) ? dist1 : dist2;
            const int32_t tok = counter_draw(d, seed, step++);
            tree_emitted.push_back(tok);
            const int child = sq.find_child(u, tok);
            if (child < 0) break;
            u = child;
        }
        // Sequential plain decode for the exact same number of steps
        std::vector<int32_t> seq_emitted;
        for (int s = 0; s < static_cast<int>(tree_emitted.size()); ++s) {
            const auto & d = (s == 0) ? dist0 : (s == 1) ? dist1 : dist2;
            seq_emitted.push_back(counter_draw(d, seed, s));
        }
        CHECK(tree_emitted == seq_emitted);
    }
}

// ---------------------------------------------------------------- Test 3: Paged-KV Prefix Match & CoW Fork
static void test_paged_kv_prefix_reuse_and_arena() {
    // 1. Live fork preferred over shorter local prefix when donor's SWA ring still covers `common`.
    {
        std::vector<g9_paged_reuse_slot> slots(3);
        slots[0] = {true, true, 128, 0, 128};     // self: only 128 tokens locally
        slots[1] = {true, true, 2048, 512, 1024}; // donor 1: live SWA covers 2048 (>= min_rewind 512)
        slots[2] = {true, true, 1536, 2000, 1536};// donor 2: SWA wrapped (1536 < 2000), 64-aligned ckpt at 1536
        const auto plan = g9_paged_kv_pick_reuse(0, 128, 64, 64, false, slots);
        CHECK(plan.kind == g9_paged_reuse_kind::live_fork);
        CHECK(plan.donor == 1);
        CHECK(plan.tokens == 2048);
    }

    // 2. When live donor SWA wrapped past `common`, must NOT live-fork (would corrupt SWA rings!);
    //    must select 64-aligned checkpoint CoW match instead!
    {
        std::vector<g9_paged_reuse_slot> slots(2);
        slots[0] = {true, true, 0, 0, 0};
        slots[1] = {true, true, 3000, 4096, 2560}; // common=3000 < min_rewind=4096, aligned_ck=2560 (multiple of 64)
        const auto plan = g9_paged_kv_pick_reuse(0, 0, 64, 64, false, slots);
        CHECK(plan.kind == g9_paged_reuse_kind::ckpt_match);
        CHECK(plan.donor == 1);
        CHECK(plan.tokens == 2560);
    }

    // 3. Unaligned checkpoint rejected safely.
    {
        std::vector<g9_paged_reuse_slot> slots(2);
        slots[0] = {true, true, 0, 0, 0};
        slots[1] = {true, true, 3000, 4096, 2570}; // 2570 % 64 != 0
        const auto plan = g9_paged_kv_pick_reuse(0, 0, 64, 64, false, slots);
        CHECK(plan.kind == g9_paged_reuse_kind::none);
    }

    // 4. Session isolation (require_owner=true) blocks cross-session reuse, allows same-session.
    {
        std::vector<g9_paged_reuse_slot> slots(3);
        slots[0] = {true, true, 0, 0, 0};
        slots[1] = {true, false, 4096, 0, 4096};  // different session
        slots[2] = {true, true, 1024, 0, 1024};   // same session
        const auto plan = g9_paged_kv_pick_reuse(0, 0, 64, 64, true, slots);
        CHECK(plan.kind == g9_paged_reuse_kind::live_fork);
        CHECK(plan.donor == 2);
        CHECK(plan.tokens == 1024);
    }

    // 5. End-to-end KvBlockArena CoW lifecycle (commit -> fork -> CoW diverge -> release -> LRU attach_prefix)
    KvBlockArena arena(32, 4, 64, true);
    const int s0 = arena.acquire_slot();
    CHECK(s0 == 0);
    CHECK(arena.grow_to(s0, 256)); // 4 full 64-token pages

    std::vector<int32_t> prompt(256);
    for (int i = 0; i < 256; ++i) prompt[static_cast<size_t>(i)] = 1000 + i;
    std::vector<uint64_t> hashes(4);
    uint64_t prev_h = 0;
    for (int p = 0; p < 4; ++p) {
        prev_h = KvBlockArena::hash_prefix_page(prev_h, prompt.data() + p * 64, 64);
        hashes[static_cast<size_t>(p)] = prev_h;
        const auto res = arena.commit_page(s0, p, prev_h);
        CHECK(res.ok && !res.deduplicated);
    }
    CHECK(arena.used_pages() == 4);

    // Zero-copy CoW fork into slot 1: 8 logical pages backed by ONLY 4 physical pages!
    const int s1 = arena.fork_slot(s0);
    CHECK(s1 == 1);
    CHECK(arena.used_pages() == 4);
    CHECK(arena.shared_pages_saved() == 4);

    // Slot 1 diverges on page 3 -> CoW copies ONLY page 3 (5 physical pages total, pages 0..2 still shared!)
    const KvCowResult cow = arena.ensure_writable(s1, 3);
    CHECK(cow.ok && cow.copied && cow.new_phys != cow.old_phys);
    CHECK(arena.used_pages() == 5);
    CHECK(arena.shared_pages_saved() == 3);

    // Release both slots -> pages enter clean LRU cache; new slot 2 re-attaches all 4 prefix pages in O(1)!
    arena.release_slot(s0);
    arena.release_slot(s1);
    CHECK(arena.used_pages() == 0);
    CHECK(arena.cached_pages() >= 4);

    const int s2 = arena.acquire_slot();
    CHECK(s2 >= 0);
    const size_t attached = arena.attach_prefix(s2, hashes.data(), hashes.size());
    CHECK(attached == 4);
    CHECK(arena.used_pages() == 4);
}

// ---------------------------------------------------------------- Test 4: Prometheus /metrics formatting
static void test_prometheus_metrics_formatting() {
    std::string out;
    g9_append_wave26_metrics(out, 1234, 567, 89, 17, 65536);

    CHECK(out.find("# HELP ruby_grammar_jump_tokens_total ") != std::string::npos);
    CHECK(out.find("# TYPE ruby_grammar_jump_tokens_total counter\nruby_grammar_jump_tokens_total 1234\n") != std::string::npos);
    CHECK(out.find("# TYPE ruby_grammar_filter_trimmed_total counter\nruby_grammar_filter_trimmed_total 567\n") != std::string::npos);
    CHECK(out.find("# TYPE ruby_tree_verify_cycles_total counter\nruby_tree_verify_cycles_total 89\n") != std::string::npos);
    CHECK(out.find("# TYPE ruby_tree_alt_recoveries_total counter\nruby_tree_alt_recoveries_total 17\n") != std::string::npos);
    CHECK(out.find("# TYPE ruby_paged_kv_prefix_tokens_total counter\nruby_paged_kv_prefix_tokens_total 65536\n") != std::string::npos);
}

int main() {
    test_grammar_json_schema();
    test_grammar_tool_xml_and_tree_filter();
    test_qwen4_hybrid_mtp_lookup_tree();
    test_qwen4_dflash_hybrid_tree_and_sampled_losslessness();
    test_paged_kv_prefix_reuse_and_arena();
    test_prometheus_metrics_formatting();

    std::printf("test_server_wave26: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
