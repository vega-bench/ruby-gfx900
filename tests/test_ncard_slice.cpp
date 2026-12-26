// The cards of a run and the cut over N of them (src/core/cards.h, src/core/tsplit_cut.h): the card lists, the layer split's
// stages, replica groups, each rank's config, and the bytes a rank keeps of a tensor (slice_part / slice_copy, what
// Weights::load runs). Host only, no HIP, no model file, nothing to link:
// g++ -std=c++17 -O2 -Wall -Wextra -Isrc/core -Ithird_party/llama.cpp/ggml/include tests/test_ncard_slice.cpp
#define G9_CUT_HOST_ONLY
#include "tsplit_cut.h"
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

using namespace g9;
using Ints = std::vector<int>;
using Groups = std::vector<std::vector<int>>;

static int checks = 0, fails = 0;
#define CHECK(x) do { ++checks; if (!(x)) { ++fails; printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); } } while (0)

// fn throws a std::runtime_error whose message has every word of `want`
static bool throws(const std::function<void()> & fn, std::initializer_list<const char *> want = {}) {
    try { fn(); } catch (const std::runtime_error & e) {
        for (const char * w : want)
            if (!strstr(e.what(), w)) { printf("message \"%s\" lacks \"%s\"\n", e.what(), w); return false; }
        return true;
    }
    return false;
}

static TensorInfo tensor(const std::string & name, int64_t n0, int64_t n1 = 1, int64_t n2 = 1, ggml_type ty = GGML_TYPE_F32) {
    TensorInfo t;
    t.name = name; t.type = ty; t.n_dims = 3;
    t.ne[0] = n0; t.ne[1] = n1; t.ne[2] = n2;
    return t;
}

static void test_card_list() {
    auto p = [](const char * v, int nd = 0, bool dup = false) { return parse_card_list("G9_TSPLIT", v, nd, dup); };
    CHECK(G9_MAX_CARDS == 8);
    CHECK(p("0,1", 2) == (Ints{0, 1}));
    CHECK(p("1,0", 2) == (Ints{1, 0}));
    CHECK(p("0,1,2", 3) == (Ints{0, 1, 2}));
    CHECK(p("0,1,2,3", 4) == (Ints{0, 1, 2, 3}));
    CHECK(p("0,1,2,3,4,5,6,7", 8) == (Ints{0, 1, 2, 3, 4, 5, 6, 7}));
    CHECK(p(" 3 , 1", 4) == (Ints{3, 1}));
    CHECK(p("0,12") == (Ints{0, 12}));   // no card count: not checked

    CHECK(throws([&] { p(nullptr); }, {"G9_TSPLIT="}));
    for (const char * v : {"", " ", ",", "0,", ",1", "0,,1"}) CHECK(throws([&] { p(v); }, {"G9_TSPLIT=", "empty"}));
    for (const char * v : {"0,a", "0,1x", "0,-1", "0,+1", "0 1,2", "0,1.5", "0;1", "0,1:4", "0x1,2", "0,99999999999999999999"})
        CHECK(throws([&] { p(v); }, {v, "is not a card number"}));
    CHECK(throws([&] { p("0", 2); }, {"G9_TSPLIT=0", "want 2 to 8"}));
    CHECK(throws([&] { p("0,2", 2); }, {"no card 2", "2 visible"}));
    CHECK(throws([&] { p("0,1,2,3,4,5,6,7,8"); }, {"9 cards", "at most 8"}));
    CHECK(throws([&] { parse_card_list("--devs", "0,2", 2); }, {"--devs 0,2: "}));

    // a card twice
    CHECK(throws([&] { p("0,0", 2); }, {"card 0 twice", "G9_ALLOW_DUP_DEVS=1"}));
    CHECK(throws([&] { p("0,1,2,1", 4); }, {"card 1 twice"}));
    CHECK(p("0,0", 2, true) == (Ints{0, 0}));
    setenv("G9_ALLOW_DUP_DEVS", "1", 1);
    CHECK(p("0,1,0", 2) == (Ints{0, 1, 0}));
    CHECK(p("0,1,0,1", 2) == (Ints{0, 1, 0, 1}));
    CHECK(p("0,0,0,0,1,1,1,1", 2) == (Ints{0, 0, 0, 0, 1, 1, 1, 1}));
    CHECK(throws([&] { p("0,1,2", 2); }, {"no card 2"}));   // still has to be there
    CHECK(throws([&] { p("0,1,0,1,0,1,0,1,0", 2); }, {"at most 8"}));
    for (const char * off : {"0", ""}) {
        setenv("G9_ALLOW_DUP_DEVS", off, 1);
        CHECK(throws([&] { p("0,1,0", 2); }, {"twice"}));
    }
    unsetenv("G9_ALLOW_DUP_DEVS");
}

static void test_pipeline() {
    auto is = [](const char * v, int nd, const Ints & devs, const Ints & cuts) {
        const SplitSpec s = parse_pipeline_spec(v, nd);
        return s.devs == devs && s.cuts == cuts;
    };
    CHECK(is("1,0", 2, {1, 0}, {}));        // far, home
    CHECK(is("1,0:24", 2, {1, 0}, {24}));
    CHECK(parse_pipeline_spec("1,0:24", 2).devs.back() == 0);
    CHECK(is("0,1:1", 2, {0, 1}, {1}));
    CHECK(is("0,1,2", 3, {0, 1, 2}, {}));
    CHECK(is("0,1,2:16,32", 3, {0, 1, 2}, {16, 32}));
    CHECK(is("0,1,2,3", 4, {0, 1, 2, 3}, {}));
    CHECK(is("0,1,2,3:12,24,36", 4, {0, 1, 2, 3}, {12, 24, 36}));
    CHECK(is("7,6,5,4,3,2,1,0:1,2,3,4,5,6,7", 8, {7, 6, 5, 4, 3, 2, 1, 0}, {1, 2, 3, 4, 5, 6, 7}));

    auto bad = [](const char * v, std::initializer_list<const char *> want) { return throws([&] { parse_pipeline_spec(v, 4); }, want); };
    CHECK(bad(nullptr, {"G9_SPLIT="}));
    CHECK(bad("1", {"want 2 to 8"}));
    CHECK(bad("1,1:24", {"card 1 twice"}));
    CHECK(bad("0,4", {"no card 4"}));
    CHECK(bad("1,0:", {"empty layer number"}));
    CHECK(bad("1,0:x", {"\"x\" is not a layer number"}));
    CHECK(bad("1,0:24:3", {"\"24:3\" is not a layer number"}));
    CHECK(bad("1,0:-3", {"is not a layer number"}));
    CHECK(bad("1,0:0", {"start at 1"}));
    CHECK(bad("1,0:12,24", {"2 cards need 1 layer number", "not 2"}));
    CHECK(bad("0,1,2:16", {"3 cards need 2 layer number", "not 1"}));
    CHECK(bad("0,1,2:32,16", {"increase"}));
    CHECK(bad("0,1,2:16,16", {"increase"}));
    CHECK(parse_pipeline_spec("0,0:3", 1, true).devs == (Ints{0, 0}));
    setenv("G9_ALLOW_DUP_DEVS", "1", 1);
    CHECK(is("0,1,0,1:12,24,36", 2, {0, 1, 0, 1}, {12, 24, 36}));
    unsetenv("G9_ALLOW_DUP_DEVS");
}

static void test_replicas() {
    CHECK(parse_replica_groups("0", 2) == (Groups{{0}}));
    CHECK(parse_replica_groups("0,1", 2) == (Groups{{0}, {1}}));
    CHECK(parse_replica_groups("1,0", 2) == (Groups{{1}, {0}}));
    CHECK(parse_replica_groups("0,1,2,3", 4) == (Groups{{0}, {1}, {2}, {3}}));
    CHECK(parse_replica_groups("0,1;2,3", 4) == (Groups{{0, 1}, {2, 3}}));
    CHECK(parse_replica_groups(" 0,1 ; 2,3 ", 4) == (Groups{{0, 1}, {2, 3}}));
    CHECK(parse_replica_groups("0;1", 2) == (Groups{{0}, {1}}));
    CHECK(parse_replica_groups("0,1,2,3;4,5,6,7", 8) == (Groups{{0, 1, 2, 3}, {4, 5, 6, 7}}));
    CHECK(parse_replica_groups("0,1;2,3;4,5;6,7", 8) == (Groups{{0, 1}, {2, 3}, {4, 5}, {6, 7}}));

    auto bad = [](const char * v, std::initializer_list<const char *> want) { return throws([&] { parse_replica_groups(v, 4); }, want); };
    for (const char * v : {"", ";", "0,1;", ";0,1", "0,1;;2,3", "0,1,"}) CHECK(bad(v, {"--cards ", "empty"}));
    CHECK(bad(nullptr, {"empty"}));
    CHECK(bad("0,1;2,4", {"no card 4"}));
    CHECK(bad("0,0", {"card 0 twice"}));
    CHECK(bad("0,1;1,2", {"card 1 twice"}));   // also across groups
    CHECK(bad("0,1;2,b", {"\"b\" is not a card number"}));
    CHECK(throws([] { parse_replica_groups("0,1,2,3;4,5,6,7,8", 0); }, {"9 cards"}));
    setenv("G9_ALLOW_DUP_DEVS", "1", 1);
    CHECK(parse_replica_groups("0,1;0,1", 2) == (Groups{{0, 1}, {0, 1}}));
    unsetenv("G9_ALLOW_DUP_DEVS");
}

// ---- slices

// F32 tensor whose elements are their own index
static std::vector<int32_t> iota_of(const TensorInfo & t) {
    std::vector<int32_t> v((size_t) (t.ne[0] * t.nrows()));
    for (size_t i = 0; i < v.size(); ++i) v[i] = (int32_t) i;
    return v;
}

// what rank r keeps of t, blocks of blck elements a 4-byte word (blck 1: a word an element)
static std::vector<int32_t> keep(const TensorSlice & s, const TensorInfo & t, int r, int n, int64_t blck = 1) {
    std::vector<int32_t> src((size_t) (t.ne[0] / blck * t.nrows()));
    for (size_t i = 0; i < src.size(); ++i) src[i] = (int32_t) i;
    const SlicePart p = slice_part(s, t.ne, blck, r, n, t.name);
    std::vector<int32_t> out(src.size() / (size_t) p.parts + 1, -7);
    const uint8_t * end = slice_copy(s, p, t.ne, blck, 4, (const uint8_t *) src.data(), (uint8_t *) out.data());
    CHECK(end == (const uint8_t *) (out.data() + out.size() - 1) && out.back() == -7);   // fills it, writes nothing past it
    out.pop_back();
    return out;
}

// the ranks' parts, each element looked up by its place in the whole tensor: the parts in order are the tensor, each held by rep ranks
static bool covers(const TensorSlice & s, const TensorInfo & t, int n) {
    const std::vector<int32_t> all = iota_of(t);
    std::vector<int> seen(all.size(), 0);
    const int parts = n / s.rep;
    const int64_t C = s.chunk, step = C / parts;
    for (int r = 0; r < n; ++r) {
        const std::vector<int32_t> v = keep(s, t, r, n);
        if (v.size() != all.size() / (size_t) parts) return false;
        const int64_t w0 = s.dim == 0 ? t.ne[0] / parts : t.ne[0];
        for (size_t i = 0; i < v.size(); ++i) {
            int64_t x = (int64_t) i % w0, y = (int64_t) i / w0;   // in the part
            const int64_t rows = s.dim == 1 ? t.ne[1] / parts : t.ne[1], m = y / rows;
            y %= rows;
            int64_t & a = s.dim == 0 ? x : y;
            a = a / step * C + (r / s.rep) * step + a % step;     // in the whole
            const int64_t at = (m * t.ne[1] + y) * t.ne[0] + x;
            if (v[i] != at) return false;
            ++seen[(size_t) at];
        }
    }
    for (int k : seen) if (k != s.rep) return false;
    return true;
}

static void test_slices() {
    // the example of the comment: 8 rows of 2, chunk 4 (two chunks)
    const TensorInfo t = tensor("t", 2, 8);
    CHECK(keep({1, 4}, t, 0, 2) == (std::vector<int32_t>{0, 1, 2, 3, 8, 9, 10, 11}));
    CHECK(keep({1, 4}, t, 1, 2) == (std::vector<int32_t>{4, 5, 6, 7, 12, 13, 14, 15}));
    CHECK(keep({1, 4}, t, 2, 4) == (std::vector<int32_t>{4, 5, 12, 13}));
    CHECK(keep({1, 8}, t, 7, 8) == (std::vector<int32_t>{14, 15}));
    const TensorInfo u = tensor("u", 8, 2);
    CHECK(keep({0, 8}, u, 0, 2) == (std::vector<int32_t>{0, 1, 2, 3, 8, 9, 10, 11}));
    CHECK(keep({0, 8}, u, 3, 4) == (std::vector<int32_t>{6, 7, 14, 15}));
    CHECK(keep({0, 4}, u, 1, 2) == (std::vector<int32_t>{2, 3, 6, 7, 10, 11, 14, 15}));
    // rep: ranks 0, 1 the first half, 2, 3 the second
    const TensorSlice kv{1, 8, false, false, 2};
    CHECK(keep(kv, t, 0, 4) == keep(kv, t, 1, 4) && keep(kv, t, 2, 4) == keep(kv, t, 3, 4));
    CHECK(keep(kv, t, 0, 4) == keep({1, 8}, t, 0, 2) && keep(kv, t, 3, 4) == keep({1, 8}, t, 1, 2));
    CHECK(keep({1, 8, false, false, 4}, t, 2, 4) == iota_of(t));   // one part: every rank the whole
    // blocks of 32 elements
    const TensorInfo q = tensor("q", 256, 3);
    CHECK(keep({0, 256}, q, 1, 4, 32) == (std::vector<int32_t>{2, 3, 10, 11, 18, 19}));
    CHECK(keep({1, 3}, q, 2, 3, 32) == (std::vector<int32_t>{16, 17, 18, 19, 20, 21, 22, 23}));
    // experts (3 matrices), several chunks, both dims
    for (int n : {2, 3, 4, 8}) {
        const TensorInfo e = tensor("e", 48, 48, 3);
        CHECK(covers({1, 24}, e, n) && covers({0, 24}, e, n) && covers({1, 48}, e, n) && covers({0, 48}, e, n));
    }
    for (int rep : {2, 4, 8}) CHECK(covers({1, 24, false, false, rep}, tensor("e", 16, 48, 2), 8));

    // what does not divide
    auto part = [](TensorSlice s, int64_t n0, int64_t n1, int64_t blck, int r, int n) { return slice_part(s, tensor("w", n0, n1).ne, blck, r, n, "w"); };
    CHECK(throws([&] { part({1, 3}, 4, 6, 1, 0, 2); }, {"weights: cannot halve w"}));           // C % n
    CHECK(throws([&] { part({1, 6}, 4, 6, 1, 0, 4); }, {"cannot cut w in 4 parts"}));
    CHECK(throws([&] { part({1, 2}, 4, 6, 1, 0, 4); }, {"cannot cut w"}));                       // C < n
    CHECK(throws([&] { part({1, 0}, 4, 6, 1, 0, 2); }, {"cannot halve"}));
    CHECK(throws([&] { part({1, 4}, 4, 6, 1, 0, 2); }, {"cannot halve"}));                       // ne % C
    CHECK(throws([&] { part({2, 4}, 4, 4, 1, 0, 2); }, {"cannot halve"}));                       // dim
    CHECK(throws([&] { part({0, 64}, 64, 4, 32, 0, 4); }, {"cannot cut w"}));                    // half a block
    CHECK(part({0, 64}, 64, 4, 32, 1, 2).step == 32);
    CHECK(part({1, 64}, 64, 64, 32, 3, 4).step == 16);                                           // rows: no block to respect
    CHECK(throws([&] { part({1, 8, false, false, 3}, 4, 8, 1, 0, 4); }, {"rep 3"}));
    CHECK(throws([&] { part({1, 8, false, false, 0}, 4, 8, 1, 0, 4); }, {"rep 0"}));
    CHECK(throws([&] { part({1, 8}, 4, 8, 1, 2, 2); }, {"no part 2 of 2"}));
    CHECK(throws([&] { part({1, 8}, 4, 8, 1, -1, 2); }, {"no part -1"}));
    CHECK(throws([&] { part({1, 8}, 4, 8, 1, 0, 1); }, {"no part 0 of 1"}));
}

// ---- the configs and cuts

// a dense (or MoE) Qwen of toy width whose heads divide by 8, GDN block 0, attention block 1
static QwenConfig qwen(int n_head, int n_head_kv, bool moe) {
    QwenConfig c;
    c.n_layer = c.n_layer_all = 2; c.is_recr = {true, false};
    c.n_embd = 8; c.n_vocab = 64; c.n_ff = 2048;
    c.n_head = n_head; c.n_head_kv = n_head_kv; c.head_dim = 4;
    c.ssm_conv = 4; c.ssm_state = 2; c.ssm_k_heads = 16; c.ssm_v_heads = 32; c.ssm_inner = 64;   // key_dim 32
    if (moe) { c.moe = true; c.expert_ff = 2048; c.shexp_ff = 2048; c.n_expert = 2; }
    return c;
}

static std::vector<TensorInfo> qwen_tensors(const QwenConfig & c) {
    const int E = c.n_embd;
    std::vector<TensorInfo> v = {
        tensor("blk.0.attn_qkv.weight", E, c.conv_dim()), tensor("blk.0.attn_gate.weight", E, c.ssm_inner),
        tensor("blk.0.attn_qkv_gate.weight", E, c.conv_dim() + c.ssm_inner), tensor("blk.0.ssm_conv1d.weight", c.ssm_conv, c.conv_dim()),
        tensor("blk.0.ssm_beta.weight", E, c.ssm_v_heads), tensor("blk.0.ssm_beta_alpha.weight", E, 2 * c.ssm_v_heads),
        tensor("blk.0.ssm_dt.bias", c.ssm_v_heads), tensor("blk.0.ssm_a", c.ssm_v_heads), tensor("blk.0.ssm_out.weight", c.ssm_inner, E),
        tensor("blk.1.attn_q.weight", E, 2 * c.n_head * c.head_dim), tensor("blk.1.attn_k.weight", E, c.n_head_kv * c.head_dim),
        tensor("blk.1.attn_v.weight", E, c.n_head_kv * c.head_dim), tensor("blk.1.attn_output.weight", c.n_head * c.head_dim, E),
    };
    if (c.moe) {
        for (const char * n : {"ffn_gate_exps", "ffn_up_exps"}) v.push_back(tensor(std::string("blk.1.") + n + ".weight", E, c.expert_ff, c.n_expert));
        v.push_back(tensor("blk.1.ffn_gate_up_exps.weight", E, 2 * c.expert_ff, c.n_expert));
        v.push_back(tensor("blk.1.ffn_down_exps.weight", c.expert_ff, E, c.n_expert));
        v.push_back(tensor("blk.1.ffn_up_shexp.weight", E, c.shexp_ff)); v.push_back(tensor("blk.1.ffn_down_shexp.weight", c.shexp_ff, E));
    } else {
        for (const char * n : {"ffn_gate", "ffn_up"}) v.push_back(tensor(std::string("blk.1.") + n + ".weight", E, c.n_ff));
        v.push_back(tensor("blk.1.ffn_down.weight", c.n_ff, E));
    }
    return v;
}

static bool same_cut(const TensorSlice & a, const TensorSlice & b) {
    return a.dim == b.dim && a.chunk == b.chunk && a.same == b.same && a.full == b.full && a.rep == b.rep;
}

static void test_qwen() {
    for (const bool moe : {false, true}) for (const int kv : {1, 2, 4, 8}) for (const int n : {2, 4, 8}) {
        const QwenConfig c = qwen(16, kv, moe), r = ts_config(c, n), s = rs_config(c, n);
        const int hkv = std::max(1, kv / n), rep = std::max(1, n / kv);
        CHECK(r.n_head == 16 / n && r.n_head_kv == hkv && r.ssm_k_heads == 16 / n && r.ssm_v_heads == 32 / n && r.ssm_inner == 64 / n && r.n_ff == 2048 / n);
        CHECK(r.key_dim() == c.key_dim() / n && r.conv_dim() == c.conv_dim() / n && r.head_v_dim() == c.head_v_dim());
        if (moe) CHECK(r.expert_ff == 2048 / n && r.shexp_ff == 2048 / n);
        CHECK(s.n_head == 16 / n && s.n_head_kv == hkv && s.ssm_k_heads == 16 / n && s.ssm_v_heads == 32 / n && s.ssm_inner == 64 / n);
        CHECK(s.n_ff == c.n_ff && s.expert_ff == c.expert_ff && s.shexp_ff == c.shexp_ff);
        for (const TensorInfo & t : qwen_tensors(c)) {
            const TensorSlice cut = ts_slice(c, t, n);
            const bool k = t.name == "blk.1.attn_k.weight" || t.name == "blk.1.attn_v.weight";
            CHECK(cut.dim >= 0 && cut.rep == (k ? rep : 1));
            CHECK(covers(cut, t, n));
            const SlicePart p = slice_part(cut, t.ne, 1, n - 1, n, t.name);
            const int64_t left = t.ne[cut.dim] / p.parts;
            if (k) CHECK(left == (int64_t) r.n_head_kv * r.head_dim);   // the loaded shape is the rank's config
            if (t.name == "blk.1.attn_q.weight") CHECK(left == 2 * (int64_t) r.n_head * r.head_dim);
            if (t.name == "blk.0.attn_qkv.weight") CHECK(left == r.conv_dim());
            if (t.name == "blk.0.ssm_a") CHECK(left == r.ssm_v_heads);
        }
        // a rank's q heads all read the KV head(s) it holds
        for (int rank = 0; rank < n; ++rank) for (int h = 0; h < r.n_head; ++h) {
            const int kv_of = (rank * r.n_head + h) / (16 / kv);
            CHECK(kv_of / hkv == rank / rep);
        }
    }
    // no n_ranks: two cards
    const QwenConfig c = qwen(16, 4, true), a = ts_config(c), b = ts_config(c, 2);
    CHECK(a.n_head == b.n_head && a.n_head_kv == b.n_head_kv && a.n_ff == b.n_ff && a.expert_ff == b.expert_ff && rs_config(c).n_head == 8);
    for (const TensorInfo & t : qwen_tensors(c)) CHECK(same_cut(ts_slice(c, t), ts_slice(c, t, 2)) && ts_slice(c, t).rep == 1);
    // mirrored
    for (const char * n : {"token_embd.weight", "output.weight", "blk.0.attn_norm.weight", "blk.1.attn_q_norm.weight", "blk.0.ssm_norm.weight", "blk.x"})
        CHECK(ts_slice(c, tensor(n, 8, 8), 4).dim < 0);

    // three cards: heads that divide by 3
    QwenConfig three = qwen(12, 3, false);
    three.ssm_k_heads = 12; three.ssm_v_heads = 24; three.ssm_inner = 48; three.n_ff = 768;
    CHECK(ts_config(three, 3).n_head == 4 && ts_config(three, 3).n_head_kv == 1 && ts_config(three, 3).n_ff == 256);
    for (const TensorInfo & t : qwen_tensors(three)) CHECK(covers(ts_slice(three, t, 3), t, 3));

    // refused; two cards with the messages they always had
    auto ts = [](QwenConfig x, int n) { return [x, n] { ts_config(x, n); }; };
    auto rs = [](QwenConfig x, int n) { return [x, n] { rs_config(x, n); }; };
    CHECK(throws(ts(qwen(15, 2, false), 2), {"tensor split: odd attention head count (15)"}));
    CHECK(throws(ts(qwen(16, 3, false), 2), {"tensor split: odd KV head count (3)"}));
    CHECK(throws(ts(qwen(16, 3, false), 4), {"KV head count (3)", "over 4 cards"}));
    CHECK(throws(ts(qwen(16, 6, false), 4), {"KV head count (6)"}));
    CHECK(throws(ts(qwen(16, 2, false), 3), {"attention head count (16)", "over 3 cards"}));
    CHECK(throws(ts(qwen(16, 0, false), 2), {"no attention head left"}));
    CHECK(throws(rs(qwen(16, 3, true), 2), {"row split: an odd head count"}));
    CHECK(throws(rs(qwen(12, 2, true), 8), {"row split:", "over 8 cards"}));
    QwenConfig f = qwen(16, 2, false);
    f.n_ff = 768;
    CHECK(throws(ts(f, 2), {"tensor split: half feed-forward width % 256"}));
    CHECK(throws(ts(f, 4), {"1/4 feed-forward width % 256"}));
    f = qwen(16, 2, true); f.expert_ff = 768;
    CHECK(throws(ts(f, 2), {"tensor split: half expert width % 256"}));
    for (int n : {-1, 0, 1, 9}) CHECK(throws(ts(qwen(16, 2, false), n), {"want 2 to 8"}) && throws(rs(qwen(16, 2, false), n), {"want 2 to 8"}));
}

static void test_glimmer() {
    GlimmerConfig c;
    c.n_layer = 1; c.n_embd = 8; c.n_ff = 4096; c.n_vocab = 64; c.n_head = 16; c.n_head_kv = 2; c.head_dim = 4;
    const int E = c.n_embd, hq = c.n_head * c.head_dim;
    for (const int kv : {1, 2, 4, 8}) for (const int n : {2, 4, 8}) {
        c.n_head_kv = kv;
        const GlimmerConfig r = glimmer_ts_config(c, n);
        const int rep = std::max(1, n / kv);
        CHECK(r.n_head == 16 / n && r.n_head_kv == std::max(1, kv / n) && r.n_ff == 4096 / n && r.n_vocab == c.n_vocab);
        for (const TensorInfo & t : {tensor("output.weight", E, c.n_vocab), tensor("blk.0.attn_q.weight", E, hq), tensor("blk.0.attn_gate.weight", E, hq),
                                     tensor("blk.0.attn_k.weight", E, kv * 4), tensor("blk.0.attn_v.weight", E, kv * 4), tensor("blk.0.attn_output.weight", hq, E),
                                     tensor("blk.0.ffn_gate.weight", E, c.n_ff), tensor("blk.0.ffn_up.weight", E, c.n_ff), tensor("blk.0.ffn_down.weight", c.n_ff, E)}) {
            const TensorSlice s = glimmer_ts_slice(c, t, n);
            const bool k = t.name == "blk.0.attn_k.weight" || t.name == "blk.0.attn_v.weight";
            CHECK(s.dim >= 0 && s.rep == (k ? rep : 1) && covers(s, t, n));
            if (k) CHECK(t.ne[1] / slice_part(s, t.ne, 1, 0, n, t.name).parts == r.n_head_kv * r.head_dim);
            if (n == 2) CHECK(same_cut(s, glimmer_ts_slice(c, t)));
        }
        CHECK(glimmer_ts_slice(c, tensor("blk.0.attn_norm.weight", E), n).dim < 0 && glimmer_ts_slice(c, tensor("token_embd.weight", E, 64), n).dim < 0);
    }
    c.n_head_kv = 2;
    CHECK(glimmer_ts_config(c).n_head == 8 && glimmer_ts_config(c).n_head_kv == 1 && glimmer_ts_config(c).n_ff == 2048);

    // the head and the embedding
    const TensorInfo out = tensor("output.weight", E, 64), out2 = tensor("output.weight", E, 66), emb = tensor("token_embd.weight", E, 64);
    GlimmerConfig c2 = c;
    c2.n_vocab = 66;   // over two cards, not four
    CHECK(glimmer_ts_slice(c2, out2).dim == 1 && glimmer_ts_slice(c2, out2, 4).dim < 0);
    for (int n : {2, 4, 8}) for (int rank = 0; rank < n; ++rank) {
        CHECK(!glimmer_skip(out, rank, false, n));                              // split: every rank loads its part
        CHECK(glimmer_skip(out2, rank, false, n) == (n > 2 && rank > 0));       // whole: rank 0
        CHECK(glimmer_skip(emb, rank, false, n));                               // on the host
        CHECK(glimmer_skip(emb, rank, true, n) == (rank > 0));                  // tied: rank 0's head
        CHECK(!glimmer_skip(tensor("blk.0.attn_q.weight", E, hq), rank, false, n));
    }
    CHECK(!glimmer_skip(out, -1, false) && glimmer_skip(emb, -1, false) && !glimmer_skip(emb, -1, true));   // one card

    // refused
    auto g = [&](int h, int kv, int ff, int n) { GlimmerConfig x = c; x.n_head = h; x.n_head_kv = kv; x.n_ff = ff; return [x, n] { glimmer_ts_config(x, n); }; };
    CHECK(throws(g(15, 1, 4096, 2), {"tensor split: odd head count (15 q / 1 kv)"}));
    CHECK(throws(g(16, 3, 4096, 2), {"tensor split: odd head count (16 q / 3 kv)"}));
    CHECK(throws(g(16, 3, 4096, 4), {"over 4 cards (16 q / 3 kv)"}));
    CHECK(throws(g(16, 2, 768, 2), {"tensor split: half feed-forward width % 256"}));
    CHECK(throws(g(16, 2, 1536, 4), {"1/4 feed-forward width"}));
    CHECK(throws(g(16, 2, 4096, 16), {"want 2 to 8"}));
}

int main() {
    unsetenv("G9_ALLOW_DUP_DEVS");
    unsetenv("G9_GL_TS_LM");
    test_card_list();
    test_pipeline();
    test_replicas();
    test_slices();
    test_qwen();
    test_glimmer();
    printf("test_ncard_slice: %d checks, %d failed\n", checks, fails);
    return fails != 0;
}
