// Unit tests for src/core/repo_index.h + src/core/ngram_pool.h RepoNgramIndex hook (pure C++17, zero HIP).
// Build: clang++ -std=c++17 -O2 -Wall -Wextra -pthread -Isrc/core tests/test_repo_index.cpp -o /tmp/test_repo_index
#include "repo_index.h"
#include "ngram_pool.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace g9;
using Toks = std::vector<int32_t>;

static int checks = 0, fails = 0;
#define CHECK(x) do { ++checks; if (!(x)) { ++fails; printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); } } while (0)

// Simple deterministic word/punct tokenizer for unit tests (maps each token string to a stable positive ID)
static void simple_tokenize(const std::string & text, Toks & out) {
    out.clear();
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        if (text[i] == ' ' || text[i] == '\t' || text[i] == '\r') {
            ++i;
            continue;
        }
        std::string tok;
        if (text[i] == '\n') {
            tok = "\n";
            ++i;
        } else if (std::isalnum((unsigned char) text[i]) || text[i] == '_') {
            while (i < n && (std::isalnum((unsigned char) text[i]) || text[i] == '_')) tok.push_back(text[i++]);
        } else {
            tok.push_back(text[i++]);
        }
        // FNV-1a 31-bit positive token ID
        uint32_t h = 2166136261u;
        for (unsigned char c : tok) { h ^= c; h *= 16777619u; }
        out.push_back((int32_t) ((h & 0x3FFFFFFFu) + 1u));
    }
}

static Toks tok_of(const std::string & s) {
    Toks v;
    simple_tokenize(s, v);
    return v;
}

static void write_text_file(const std::string & path, const std::string & data) {
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(data.data(), (std::streamsize) data.size());
}

static void test_suffix_automaton() {
    SuffixAutomaton sam(1024);
    const Toks s1 = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100};
    const Toks s2 = {10, 20, 30, 40, 99, 98, 97};
    sam.push_span(s1.data(), s1.size());
    sam.push_span(s2.data(), s2.size());

    int32_t out[32];
    int c = 0;
    // Matches 6-token suffix (20..70) in s1 -> predicts 80, 90, 100
    const Toks q1 = {1, 2, 20, 30, 40, 50, 60, 70};
    int len = sam.match_suffix([&](int i) { return q1[i]; }, (int) q1.size(), out, 24, c, 4);
    CHECK(len == 6 && c == 3 && out[0] == 80 && out[1] == 90 && out[2] == 100);

    // Query ending right at the end of s2 (no continuation for full s2, falls back via suffix link or returns 0)
    const Toks q_end = {10, 20, 30, 40, 99, 98, 97};
    len = sam.match_suffix([&](int i) { return q_end[i]; }, (int) q_end.size(), out, 24, c, 4);
    CHECK(len == 0 && c == 0);

    // Never crosses separator between s1 and s2
    const Toks q_cross = {80, 90, 100, 10, 20, 30};
    len = sam.match_suffix([&](int i) { return q_cross[i]; }, (int) q_cross.size(), out, 24, c, 4);
    CHECK(len == 0 && c == 0);
}

static void test_strip_line_prefixes() {
    const std::string numbered =
        "   1:     int compute_alpha(int x) {\n"
        "   2|         return x * 2 + 1;\n"
        "   3\t    }\n"
        "  42\xE2\x86\x92    float beta = 3.5f;\n"
        "\n"
        "        // plain indented comment\n";
    const std::string stripped = RepoNgramIndex::strip_line_prefixes(numbered);
    const std::string expected =
        "int compute_alpha(int x) {\n"
        "return x * 2 + 1;\n"
        "}\n"
        "float beta = 3.5f;\n"
        "// plain indented comment";
    CHECK(stripped == expected);
}

static void test_directory_walker_and_lookup() {
    const std::string base = "/tmp/g9_repo_index_test_" + std::to_string(::getpid());
    auto mk = [&](const std::string & rel) { ::mkdir((base + rel).c_str(), 0755); };
    ::mkdir(base.c_str(), 0755);
    mk("/src");
    mk("/.git");
    mk("/build");
    mk("/node_modules");
    mk("/.hidden");

    const std::string code_a =
        "namespace demo {\n"
        "    int fast_matrix_multiply(int rows, int cols, float scale) {\n"
        "        int accum = rows * cols;\n"
        "        return accum + 42;\n"
        "    }\n"
        "}\n";
    const std::string code_b =
        "   10:     std::vector<int> build_sparse_tree(int depth, int width) {\n"
        "   11:         std::vector<int> nodes;\n"
        "   12:         nodes.reserve(depth * width);\n"
        "   13:         return nodes;\n"
        "   14:     }\n";

    write_text_file(base + "/src/alpha.cpp", code_a);
    write_text_file(base + "/src/beta.cpp", code_b);
    // Ignored directories
    write_text_file(base + "/.git/HEAD", "ref: refs/heads/main unique_git_sentinel_token_xyz\n");
    write_text_file(base + "/build/gen.cpp", "int unique_build_dir_sentinel_token_abc = 123;\n");
    write_text_file(base + "/node_modules/mod.js", "function unique_node_modules_sentinel_token_def() { return 7; }\n");
    write_text_file(base + "/.hidden/sec.cpp", "int unique_hidden_dir_sentinel_token_ghi = 99;\n");
    // Binary files (by extension and by NUL byte)
    write_text_file(base + "/src/obj.o", "int unique_obj_ext_sentinel_token = 1;\n");
    write_text_file(base + "/src/raw.txt", std::string("int unique_nul_binary_sentinel = 1;\0\0\0binary", 45));
    // Oversized file (> 256 KB)
    std::string huge(280 * 1024, 'a');
    huge.insert(0, "int unique_oversized_file_sentinel_token = 777;\n");
    write_text_file(base + "/src/huge.cpp", huge);

    RepoNgramIndex::Config cfg;
    cfg.max_tokens = 200000;
    cfg.max_file_bytes = 256 * 1024;
    RepoNgramIndex idx(cfg);

    const size_t n_files = idx.index_directory(base, simple_tokenize);
    const auto st = idx.stats();
    CHECK(n_files == 2 && st.files_indexed == 2 && st.tokens_indexed > 20);

    int32_t out[32];
    int c = 0;

    // 1. Query matching alpha.cpp (6+ tokens) -> predicts continuation accurately
    const Toks q_alpha = tok_of("int fast_matrix_multiply(int rows, int cols, float");
    const Toks exp_alpha = tok_of("scale) {");
    int len = idx.offer(q_alpha, out, 24, c);
    CHECK(len >= 6 && c >= (int) exp_alpha.size());
    for (size_t i = 0; i < exp_alpha.size(); ++i) CHECK(out[i] == exp_alpha[i]);

    // 2. Query matching beta.cpp WITHOUT line numbers (hits stripped index!)
    const Toks q_beta = tok_of("std::vector<int> build_sparse_tree(int depth,");
    const Toks exp_beta = tok_of("int width) {");
    len = idx.offer(q_beta, out, 24, c);
    CHECK(len >= 6 && c >= (int) exp_beta.size());
    for (size_t i = 0; i < exp_beta.size(); ++i) CHECK(out[i] == exp_beta[i]);

    // 3. Ignored directories, binaries, and oversized files must NOT be indexed
    for (const char * ignored : {
             "ref: refs/heads/main unique_git_sentinel_token_xyz",
             "int unique_build_dir_sentinel_token_abc =",
             "function unique_node_modules_sentinel_token_def(",
             "int unique_hidden_dir_sentinel_token_ghi =",
             "int unique_obj_ext_sentinel_token =",
             "int unique_nul_binary_sentinel =",
             "int unique_oversized_file_sentinel_token ="}) {
        const Toks q = tok_of(ignored);
        CHECK(idx.offer(q, out, 8, c) == 0 && c == 0);
    }

    // 4. Incremental file add + session-turn ingestion
    write_text_file(base + "/src/gamma.cpp", "double incremental_gamma_fn(double a, double b) { return a + b; }\n");
    CHECK(idx.add_file(base + "/src/gamma.cpp", simple_tokenize));
    const Toks q_gamma = tok_of("double incremental_gamma_fn(double a, double");
    const Toks exp_gamma = tok_of("b) {");
    len = idx.offer(q_gamma, out, 16, c);
    CHECK(len >= 6 && c >= (int) exp_gamma.size() && out[0] == exp_gamma[0]);

    const Toks turn = {7001, 7002, 7003, 7004, 7005, 7006, 7007, 7008};
    CHECK(idx.add_tokens(turn) == turn.size());
    // 4-gram fallback match on turn
    const Toks q_turn4 = {9999, 7001, 7002, 7003, 7004};
    len = idx.offer(q_turn4, out, 24, c);
    CHECK(len == 4 && c == 4 && out[0] == 7005 && out[3] == 7008);

    // 5. Env var helper check
    setenv("G9_REPO_INDEX", base.c_str(), 1);
    CHECK(RepoNgramIndex::env_dir() == base);
    unsetenv("G9_REPO_INDEX");
    CHECK(RepoNgramIndex::env_dir().empty());

    // Cleanup temp directory
    const std::string rm_cmd = "rm -rf " + base;
    (void) std::system(rm_cmd.c_str());
}

static void test_budget_and_thread_safety() {
    RepoNgramIndex::Config cfg;
    cfg.max_tokens = 10000;
    cfg.sam_max_tokens = 2048;
    RepoNgramIndex idx(cfg);

    // Fill past budget and verify strict cap
    Toks chunk(4000);
    for (int r = 0; r < 5; ++r) {
        for (size_t i = 0; i < chunk.size(); ++i) chunk[i] = 100 + r * 5000 + (int32_t) i;
        idx.add_tokens(chunk);
    }
    const auto st = idx.stats();
    CHECK(st.tokens_indexed <= cfg.max_tokens && st.budget_reached);

    // Live concurrent readers + writers under shared_mutex
    RepoNgramIndex::Config cfg2;
    cfg2.max_tokens = 200000;
    cfg2.sam_max_tokens = 4096;
    RepoNgramIndex live(cfg2);
    std::atomic<bool> stop{false};
    std::atomic<int> bad{0};

    std::thread writer([&] {
        for (int b = 0; b < 100; ++b) {
            Toks t(200);
            for (int i = 0; i < 200; ++i) t[i] = 1000 + b * 200 + i;
            live.add_tokens(t);
        }
        stop.store(true, std::memory_order_release);
    });

    std::vector<std::thread> readers;
    for (int r = 0; r < 4; ++r) {
        readers.emplace_back([&, r] {
            int32_t out[24];
            Toks q(6);
            int iter = 0;
            while (!stop.load(std::memory_order_acquire) || iter < 500) {
                const int base = 1000 + ((iter * 37 + r * 13) % 10000);
                for (int i = 0; i < 6; ++i) q[i] = base + i;
                int c = 0;
                const int l = live.offer(q, out, 24, c);
                if (c < 0 || c > 24 || (l > 0) != (c > 0)) ++bad;
                for (int i = 0; i < c; ++i) if (out[i] < 0) ++bad;
                ++iter;
            }
        });
    }
    writer.join();
    for (auto & th : readers) th.join();
    CHECK(bad.load() == 0);

    // Frozen lock-free reads
    live.freeze();
    CHECK(live.is_frozen());
    CHECK(live.add_tokens(Toks{1, 2, 3, 4, 5, 6}) == 0); // rejected while frozen
    int32_t out[24];
    int c = 0;
    const int l = live.offer(Toks{1000, 1001, 1002, 1003, 1004, 1005}, out, 8, c);
    CHECK(l == 6 && c == 8 && out[0] == 1006 && out[7] == 1013);
}

static void test_sub_microsecond_latency() {
    // 1,000,000-token index (~16 MB RAM), verify < 1 us average lookup latency across 50,000 mixed queries!
    RepoNgramIndex::Config cfg;
    cfg.max_tokens = 1000000;
    cfg.sam_max_tokens = 0; // pure rolling-hash tables for large-corpus benchmark
    RepoNgramIndex idx(cfg);

    std::mt19937 rng(7);
    Toks corpus(990000);
    for (size_t i = 0; i < corpus.size(); ++i) {
        // Mix of repeated 32-token code idioms and random identifiers
        corpus[i] = (i % 64 < 32) ? (int32_t) (50000 + (i % 32) + ((i / 64) % 500) * 32) : (int32_t) (rng() % 30000);
    }
    idx.add_tokens(corpus);
    idx.freeze();

    const size_t mb = idx.memory_bytes() >> 20;
    CHECK(idx.memory_bytes() < 32u * 1024u * 1024u);

    constexpr int QUERIES = 50000;
    std::vector<Toks> queries(QUERIES, Toks(8));
    for (int i = 0; i < QUERIES; ++i) {
        if ((i & 1) == 0) {
            const size_t pos = (size_t) (rng() % (corpus.size() - 40));
            for (int k = 0; k < 8; ++k) queries[i][k] = corpus[pos + k];
        } else {
            for (int k = 0; k < 8; ++k) queries[i][k] = 900000 + (int32_t) (rng() % 50000);
        }
    }

    int32_t out[24];
    long hits = 0, total_toks = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < QUERIES; ++i) {
        int c = 0;
        const int l = idx.offer(queries[i], out, 24, c);
        if (l > 0) { ++hits; total_toks += c; }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / (double) QUERIES;
    printf("  1M-token repo index (%zu MiB RAM): %.1f ns/lookup (%ld/%d hits, %ld draft toks)\n",
           mb, ns, hits, QUERIES, total_toks);
    CHECK(hits >= QUERIES / 2 - 100);
    CHECK(ns < 1000.0); // < 1 us lookup requirement!
}

static void test_ngram_stack_integration() {
    RepoNgramIndex::Config cfg;
    cfg.max_tokens = 100000;
    RepoNgramIndex repo(cfg);
    // Repo knows sequence 500..529
    Toks repo_seq;
    for (int i = 0; i < 30; ++i) repo_seq.push_back(500 + i);
    repo.add_tokens(repo_seq);
    repo.freeze();

    NgramStack stack;
    CHECK(stack.repo_index() == nullptr);
    stack.set_repo_index(&repo);
    CHECK(stack.repo_index() == &repo);

    auto run_offer = [&](const Toks & h, int nmax, int & len) {
        LookupIndex ic, ia;
        for (size_t i = 0; i + 1 < h.size(); ++i) ic.push(h[i]);
        Toks out((size_t) nmax + 1, -777);
        int c = 0;
        len = stack.offer_stacked(ic, ia, [&](int i) { return h[i]; }, (int) h.size(), out.data(), nmax, c);
        CHECK(out[nmax] == -777 && c >= 0 && c <= nmax && (len > 0) == (c > 0));
        out.resize((size_t) c);
        return out;
    };

    // 1. Local trail & pools empty -> falls through to RepoNgramIndex!
    stack.begin_reply({1, 2, 3});
    int len = 0;
    const Toks h_repo = {1, 2, 3, 500, 501, 502, 503, 504, 505};
    const Toks d1 = run_offer(h_repo, 8, len);
    CHECK(len == 6 && stack.src == NgramStack::REPO && stack.n_offer[NgramStack::REPO] == 1);
    CHECK(d1 == (Toks{506, 507, 508, 509, 510, 511, 512, 513}));

    // 2. Teach NgramModPool a different continuation for a 12-token key ending in 500..505 -> MOD takes precedence over REPO!
    Toks mod_seq = {10, 11, 12, 13, 14, 15, 500, 501, 502, 503, 504, 505, 888, 889};
    stack.begin_reply(mod_seq);
    stack.begin_reply({99});
    const Toks h_mod(mod_seq.begin(), mod_seq.begin() + 12);
    const Toks d2 = run_offer(h_mod, 4, len);
    CHECK(stack.src == NgramStack::MOD && d2 == (Toks{888, 889}));

    // 3. Local context (LookupTrail) takes precedence over BOTH MOD and REPO!
    const Toks h_trail = {500, 501, 502, 503, 504, 505, 777, 778, 901, 902, 500, 501, 502, 503, 504, 505};
    const Toks d3 = run_offer(h_trail, 2, len);
    CHECK(stack.src == NgramStack::TRAIL && d3 == (Toks{777, 778}));

    // 4. With G9_NGRAM_STACK=0 and repo attached, repo fallback still serves drafts
    setenv("G9_NGRAM_STACK", "0", 1);
    NgramStack repo_only;
    unsetenv("G9_NGRAM_STACK");
    CHECK(!repo_only.on);
    repo_only.set_repo_index(&repo);
    int32_t out[8];
    int c = 0;
    const int rl = repo_only.offer_pools([&](int i) { return h_repo[i]; }, (int) h_repo.size(), out, 4, c);
    CHECK(rl == 6 && c == 4 && repo_only.src == NgramStack::REPO && out[0] == 506);
}

int main() {
    for (const char * v : {"G9_REPO_INDEX", "G9_REPO_INDEX_MAX_TOKENS", "G9_REPO_INDEX_MAX_FILE_KB",
                           "G9_REPO_INDEX_MIN_MATCH", "G9_REPO_INDEX_SAM_TOKENS", "G9_NGRAM_STACK"}) {
        unsetenv(v);
    }
    test_suffix_automaton();
    test_strip_line_prefixes();
    test_directory_walker_and_lookup();
    test_budget_and_thread_safety();
    test_sub_microsecond_latency();
    test_ngram_stack_integration();
    printf("%s: %d checks, %d failed\n", fails ? "FAIL" : "PASS", checks, fails);
    return fails ? 1 : 0;
}
