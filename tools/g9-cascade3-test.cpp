#include "../src/models/nemotron-cascade3/cascade.h"
#include "llama.h"
#include "text.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace g9;

namespace g9 {
struct CascadeFixture {
    static std::vector<char> snapshot(const Cascade &m) {
        // Only initialized rows are live. Compare them byte for byte, including
        // all recurrent state, conv history and final logits across all stages.
        return m.snapshot_state();
    }
};
} // namespace g9

using Clock = std::chrono::steady_clock;
static double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

static bool compare(Cascade &m, const std::vector<int32_t> &seed) {
    std::vector<int32_t> input;
    for (int i = 0; i < Cascade::chunk + 9; i++)
        input.push_back(seed[i % seed.size()]);
    m.reset();
    auto t = Clock::now();
    m.prefill(input);
    m.sync();
    double bat = seconds(t);
    auto ref = CascadeFixture::snapshot(m);
    m.reset();
    t = Clock::now();
    for (auto id : input)
        m.decode(id);
    m.sync();
    double serial = seconds(t);
    auto actual = CascadeFixture::snapshot(m);
    bool exact = ref == actual;
    if (!exact) {
        size_t first = std::mismatch(ref.begin(), ref.end(), actual.begin()).first - ref.begin();
        printf("first state mismatch byte %zu of %zu, batched %d sequential %d\n", first, ref.size(), ref[first],
               actual[first]);
        for (int l = 0; l < 23; l++) {
            size_t start = size_t(l) * CASCADE_SSM_LAYER_BYTES;
            int changed = 0;
            for (size_t j = start; j < start + CASCADE_SSM_LAYER_BYTES; j++)
                changed += ref[j] != actual[j];
            if (changed)
                printf("SSM %d changed bytes %d\n", l, changed);
        }
    }
    printf("state_equal=%d rows=%zu batched=%.3f sequential=%.3f tok/s speedup=%.3fx\n", exact, input.size(),
           input.size() / bat, input.size() / serial, serial / bat);
    m.reset();
    return exact;
}

static int needle(Cascade &m, Text &tx, int ctx) {
    std::string filler;
    for (int i = 0; i < 3500; i++)
        filler += "Archive record " + std::to_string(i) + ". The afternoon mail was delivered to the library.\n";
    auto fill = tx.tokenize(filler, false, false);
    std::string marker = "[ARCHIVE CONTENT]", rendered;
    tx.chat_tokens({{"user", "Read this archive and retrieve the secret code.\n" + marker +
                                 "\nWhat was the secret code? Reply only with the code."}},
                   true, false, &rendered);
    size_t split = rendered.find(marker);
    if (split == std::string::npos)
        throw std::runtime_error("needle template marker missing");
    auto prompt = tx.tokenize(rendered.substr(0, split), true, true);
    auto suffix = tx.tokenize(rendered.substr(split + marker.size()), false, true);
    auto code = tx.tokenize("\nThe secret code is COBALT-7391. Remember this exact code.\n", false, false);
    size_t n = ctx - 16 - prompt.size() - code.size() - suffix.size();
    if (n > fill.size())
        throw std::runtime_error("not enough filler");
    fill.resize(n);
    fill.insert(fill.begin() + n / 4, code.begin(), code.end());
    prompt.insert(prompt.end(), fill.begin(), fill.end());
    prompt.insert(prompt.end(), suffix.begin(), suffix.end());
    std::vector<float> row(m.n_vocab());
    printf("needle ctx=%d prompt=%zu depth=25%% expected=COBALT-7391\n", ctx, prompt.size());
    auto start = Clock::now();
    for (size_t j = 0; j < prompt.size(); j += 2048) {
        size_t end = std::min(j + 2048, prompt.size());
        m.prefill({prompt.begin() + j, prompt.begin() + end});
        m.sync();
        printf("prefill %zu in %.2f s\n", end, seconds(start));
    }
    std::string reply;
    for (int j = 0; j < 16; j++) {
        m.logits_to_host(row.data());
        int id = int(std::max_element(row.begin(), row.end()) - row.begin());
        if (tx.is_eog(id))
            break;
        reply += tx.piece(id);
        m.decode(id);
    }
    bool ok = reply.find("COBALT-7391") != std::string::npos;
    printf("needle_match=%d reply=%s\n", ok, reply.c_str());
    return ok ? 0 : 1;
}

// Simple prompt / n-gram lookup drafter for lossless speculative verification benchmarks.
static std::vector<int32_t> lookup_draft(const std::vector<int32_t> &hist, int max_draft) {
    std::vector<int32_t> out;
    if (max_draft <= 0 || hist.size() < 4)
        return out;
    const size_t N = hist.size();
    for (int ngram = 5; ngram >= 2; --ngram) {
        if (N <= size_t(ngram) + 1)
            continue;
        // Search backwards from the most recent occurrence for the freshest match.
        for (size_t pos = N - size_t(ngram) - 1; ; --pos) {
            bool match = true;
            for (int j = 0; j < ngram; ++j) {
                if (hist[pos + size_t(j)] != hist[N - size_t(ngram) + size_t(j)]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                const size_t start = pos + size_t(ngram);
                const int avail = int(std::min<size_t>(size_t(max_draft), N - start));
                out.assign(hist.begin() + ptrdiff_t(start), hist.begin() + ptrdiff_t(start + size_t(avail)));
                return out;
            }
            if (pos == 0)
                break;
        }
    }
    return out;
}

static bool test_graph_parity(Cascade &m, const std::vector<int32_t> &seed) {
    // Build a 116-token prompt + 32 decode tokens so decode crosses the pos=128 attention split boundary.
    std::vector<int32_t> prompt;
    while (prompt.size() < 116)
        prompt.insert(prompt.end(), seed.begin(), seed.end());
    prompt.resize(116);

    const char *orig_env = getenv("G9_CASCADE_GRAPH");
    std::string saved_env = orig_env ? orig_env : "";
    const bool had_env = orig_env != nullptr;
    auto restore_env = [&] {
        if (had_env)
            setenv("G9_CASCADE_GRAPH", saved_env.c_str(), 1);
        else
            unsetenv("G9_CASCADE_GRAPH");
    };

    const int n_steps = 32;
    std::vector<float> logits(m.n_vocab());
    std::vector<int32_t> ids_off, ids_on;
    std::vector<char> snap_off, snap_on;
    double tok_s_off = 0.0, tok_s_on = 0.0;
    int64_t rep_off_before = 0, rep_off_after = 0;
    int64_t rep_on_before = 0, rep_on_after = 0;
    int total_caps = 0;
    bool on_enabled = false;

    try {
        // 1. G9_CASCADE_GRAPH=0
        setenv("G9_CASCADE_GRAPH", "0", 1);
        rep_off_before = m.graph_replays();
        m.reset();
        m.prefill(prompt);
        m.logits_to_host(logits.data());
        auto t0 = Clock::now();
        for (int i = 0; i < n_steps; ++i) {
            int32_t id = int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
            ids_off.push_back(id);
            m.decode(id);
            m.logits_to_host(logits.data());
        }
        tok_s_off = n_steps / seconds(t0);
        rep_off_after = m.graph_replays();
        snap_off = CascadeFixture::snapshot(m);

        // 2. G9_CASCADE_GRAPH=1
        setenv("G9_CASCADE_GRAPH", "1", 1);
        on_enabled = m.graphs_enabled();
        rep_on_before = m.graph_replays();
        m.reset();
        m.prefill(prompt);
        m.logits_to_host(logits.data());
        auto t1 = Clock::now();
        for (int i = 0; i < n_steps; ++i) {
            int32_t id = int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
            ids_on.push_back(id);
            m.decode(id);
            m.logits_to_host(logits.data());
        }
        tok_s_on = n_steps / seconds(t1);
        rep_on_after = m.graph_replays();
        total_caps = m.graph_captures();
        snap_on = CascadeFixture::snapshot(m);
    } catch (...) {
        restore_env();
        throw;
    }
    restore_env();

    int tok_diffs = 0;
    for (int i = 0; i < n_steps; ++i)
        if (ids_off[i] != ids_on[i])
            ++tok_diffs;
    const bool state_eq = (snap_off == snap_on);
    const bool off_ok = (rep_off_after == rep_off_before);
    const bool on_ok = !on_enabled || (total_caps > 0 && (rep_on_after - rep_on_before) == int64_t(n_steps) * m.n_stages());
    printf("graph_parity: token_diffs=%d/%d state_equal=%d graph_on=%d off_replays=%lld on_replays=%lld "
           "total_captures=%d off=%.2f tok/s on=%.2f tok/s speedup=%.3fx\n",
           tok_diffs, n_steps, state_eq ? 1 : 0, on_enabled ? 1 : 0,
           (long long)(rep_off_after - rep_off_before), (long long)(rep_on_after - rep_on_before), total_caps,
           tok_s_off, tok_s_on, tok_s_off > 0 ? tok_s_on / tok_s_off : 0.0);
    return tok_diffs == 0 && state_eq && off_ok && on_ok;
}

static bool test_verify_n_bitexact(Cascade &m, const std::vector<int32_t> &seed, int max_k) {
    max_k = std::max(1, std::min(max_k, m.spec_max()));
    // Start at pos=118 so the first few verify_n steps cross the pos=128 attention threshold.
    std::vector<int32_t> prompt;
    while (prompt.size() < 118)
        prompt.insert(prompt.end(), seed.begin(), seed.end());
    prompt.resize(118);

    // Deterministic schedule covering every width 1..max_k plus extra random widths and all rollback regimes:
    // n_accept == 0 (full rollback), 1 (single accept), mid (partial), K-1, and K (full accept).
    struct Step {
        int K;
        int accept;
        std::vector<int32_t> toks;
    };
    uint32_t rng = 0xC45CA0E3u;
    auto next_u32 = [&] {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };

    std::vector<Step> schedule;
    for (int k = 1; k <= max_k; ++k) {
        int acc = k;
        if (k % 5 == 0)
            acc = 0; // full rollback
        else if (k % 4 == 0)
            acc = 1; // single-token rollback (graphed replay!)
        else if (k % 3 == 0)
            acc = std::max(1, k / 2); // mid partial rollback
        else if (k % 2 == 0)
            acc = k - 1; // K-1 rollback
        Step st{k, acc, {}};
        for (int j = 0; j < k; ++j)
            st.toks.push_back(seed[next_u32() % seed.size()]);
        schedule.push_back(std::move(st));
    }
    // Add 8 randomized mixed steps.
    for (int t = 0; t < 8; ++t) {
        int k = int(next_u32() % uint32_t(max_k)) + 1;
        int acc = int(next_u32() % uint32_t(k + 1));
        Step st{k, acc, {}};
        for (int j = 0; j < k; ++j)
            st.toks.push_back(seed[next_u32() % seed.size()]);
        schedule.push_back(std::move(st));
    }

    // 1. Run verify_n + commit_verify schedule.
    m.reset();
    m.prefill(prompt);
    std::vector<int32_t> committed_toks;
    std::vector<int32_t> spec_argmax_accepted;
    std::vector<std::vector<float>> spec_logits_accepted;
    std::vector<int32_t> ids(static_cast<size_t>(max_k));
    std::vector<float> row_buf(m.n_vocab()), post_buf(m.n_vocab());
    int argmax_kernel_diffs = 0;
    int post_commit_diffs = 0;
    int total_verify_rows = 0;

    for (size_t si = 0; si < schedule.size(); ++si) {
        const auto &st = schedule[si];
        const int pos_before = m.n_past();
        m.verify_n(st.toks.data(), st.K);
        m.verify_argmax(ids.data());

        std::vector<float> last_accepted_logits;
        for (int r = 0; r < st.K; ++r) {
            ++total_verify_rows;
            m.verify_logits_to_host(r, row_buf.data());
            int32_t cpu_am = int32_t(std::max_element(row_buf.begin(), row_buf.end()) - row_buf.begin());
            if (ids[r] != cpu_am)
                ++argmax_kernel_diffs;
            if (r < st.accept) {
                spec_argmax_accepted.push_back(ids[r]);
                spec_logits_accepted.push_back(row_buf);
                if (r == st.accept - 1)
                    last_accepted_logits = row_buf;
            }
        }

        m.commit_verify(st.accept);
        if (m.n_past() != pos_before + st.accept) {
            printf("verify_n FAIL: n_past=%d expected %d after step %zu\n", m.n_past(), pos_before + st.accept, si);
            return false;
        }
        for (int r = 0; r < st.accept; ++r)
            committed_toks.push_back(st.toks[r]);
        if (st.accept > 0) {
            m.logits_to_host(post_buf.data());
            if (std::memcmp(post_buf.data(), last_accepted_logits.data(), size_t(m.n_vocab()) * sizeof(float)) != 0)
                ++post_commit_diffs;
        }
    }
    const auto spec_snap = CascadeFixture::snapshot(m);

    // 2. Run sequential decode() reference over the exact same committed token stream.
    m.reset();
    m.prefill(prompt);
    int seq_argmax_diffs = 0;
    int seq_logit_diffs = 0;
    for (size_t i = 0; i < committed_toks.size(); ++i) {
        m.decode(committed_toks[i]);
        m.logits_to_host(row_buf.data());
        int32_t ref_am = int32_t(std::max_element(row_buf.begin(), row_buf.end()) - row_buf.begin());
        if (ref_am != spec_argmax_accepted[i])
            ++seq_argmax_diffs;
        if (std::memcmp(row_buf.data(), spec_logits_accepted[i].data(), size_t(m.n_vocab()) * sizeof(float)) != 0)
            ++seq_logit_diffs;
    }
    const auto ref_snap = CascadeFixture::snapshot(m);
    const bool state_eq = (spec_snap == ref_snap);

    // 3. Also verify ALL K=max_k rows (including non-accepted tail rows) of a single full-width call vs sequential.
    std::vector<int32_t> tail_toks(static_cast<size_t>(max_k));
    for (int j = 0; j < max_k; ++j)
        tail_toks[j] = seed[(j * 7 + 3) % seed.size()];
    m.reset();
    m.prefill(prompt);
    m.verify_n(tail_toks.data(), max_k);
    m.verify_argmax(ids.data());
    std::vector<std::vector<float>> full_k_logits(size_t(max_k), std::vector<float>(m.n_vocab()));
    for (int r = 0; r < max_k; ++r)
        m.verify_logits_to_host(r, full_k_logits[r].data());
    m.commit_verify(0); // rollback cleanly

    int full_k_diffs = 0;
    m.reset();
    m.prefill(prompt);
    for (int r = 0; r < max_k; ++r) {
        m.decode(tail_toks[r]);
        m.logits_to_host(row_buf.data());
        if (std::memcmp(row_buf.data(), full_k_logits[r].data(), size_t(m.n_vocab()) * sizeof(float)) != 0)
            ++full_k_diffs;
        int32_t ref_am = int32_t(std::max_element(row_buf.begin(), row_buf.end()) - row_buf.begin());
        if (ref_am != ids[r])
            ++full_k_diffs;
    }

    printf("verify_n_check: widths=1..%d steps=%zu verified_rows=%d committed=%zu "
           "argmax_kernel_diffs=%d post_commit_diffs=%d seq_argmax_diffs=%d/%zu seq_logit_diffs=%d/%zu "
           "full_k_diffs=%d/%d state_equal=%d\n",
           max_k, schedule.size(), total_verify_rows, committed_toks.size(), argmax_kernel_diffs, post_commit_diffs,
           seq_argmax_diffs, committed_toks.size(), seq_logit_diffs, committed_toks.size(), full_k_diffs, max_k,
           state_eq ? 1 : 0);

    return argmax_kernel_diffs == 0 && post_commit_diffs == 0 && seq_argmax_diffs == 0 && seq_logit_diffs == 0 &&
           full_k_diffs == 0 && state_eq;
}

static bool bench_lookup_spec(Cascade &m, Text &tx, int steps, int max_k, double *out_plain_tok_s = nullptr,
                              double *out_spec_tok_s = nullptr) {
    max_k = std::max(2, std::min(max_k, m.spec_max()));
    const std::string code_block =
        "struct ServerConfig {\n"
        "    std::string host = \"127.0.0.1\";\n"
        "    int port = 8080;\n"
        "    int max_batch_size = 16;\n"
        "    int max_context_tokens = 32768;\n"
        "    bool enable_decode_graphs = true;\n"
        "    bool enable_lookup_speculation = true;\n"
        "};\n";
    std::string rendered;
    tx.chat_tokens({{"user", "Repeat the following C++ struct verbatim without any changes or commentary:\n```cpp\n" +
                                 code_block + "```"}},
                   true, false, &rendered);
    auto prompt = tx.tokenize(rendered, true, true);

    std::vector<float> logits(m.n_vocab());

    // 1. Plain greedy decode baseline.
    m.reset();
    m.prefill(prompt);
    m.logits_to_host(logits.data());
    std::vector<int32_t> plain_ids;
    int32_t first_tok = int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
    plain_ids.push_back(first_tok);

    auto t0 = Clock::now();
    int32_t cur = first_tok;
    for (int i = 1; i < steps; ++i) {
        if (tx.is_eog(cur))
            break;
        m.decode(cur);
        m.logits_to_host(logits.data());
        cur = int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
        plain_ids.push_back(cur);
    }
    const double plain_sec = seconds(t0);
    const double plain_tok_s = plain_ids.size() > 1 ? double(plain_ids.size() - 1) / plain_sec : 0.0;

    // 2. Lossless n-gram lookup speculative decode.
    m.reset();
    m.prefill(prompt);
    m.logits_to_host(logits.data());
    std::vector<int32_t> spec_ids;
    std::vector<int32_t> full_hist = prompt;
    int32_t s_first = int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
    spec_ids.push_back(s_first);
    full_hist.push_back(s_first);

    auto t1 = Clock::now();
    cur = s_first;
    int verify_calls = 0;
    int total_drafted = 0;
    int total_draft_hits = 0;
    std::vector<int32_t> cand, pred(static_cast<size_t>(max_k));
    while (int(spec_ids.size()) < steps && !tx.is_eog(cur)) {
        const int remaining = steps - int(spec_ids.size());
        const int max_draft = std::min(max_k - 1, std::max(0, remaining - 1));
        auto drafts = lookup_draft(full_hist, max_draft);
        const int D = int(drafts.size());
        const int K = D + 1;
        cand.clear();
        cand.push_back(cur);
        cand.insert(cand.end(), drafts.begin(), drafts.end());

        m.verify_n(cand.data(), K);
        m.verify_argmax(pred.data());
        ++verify_calls;
        total_drafted += D;

        int matched = 0;
        while (matched < D && pred[matched] == drafts[matched]) {
            if (tx.is_eog(drafts[matched]))
                break;
            ++matched;
        }
        total_draft_hits += matched;

        // Commit cand[0..matched] (matched + 1 tokens) and emit drafts[0..matched-1] + pred[matched].
        const int n_accept = matched + 1;
        m.commit_verify(n_accept);

        for (int j = 0; j < matched && int(spec_ids.size()) < steps; ++j) {
            spec_ids.push_back(drafts[j]);
            full_hist.push_back(drafts[j]);
        }
        if (int(spec_ids.size()) < steps) {
            cur = pred[matched];
            spec_ids.push_back(cur);
            full_hist.push_back(cur);
        }
    }
    const double spec_sec = seconds(t1);
    const double spec_tok_s = spec_ids.size() > 1 ? double(spec_ids.size() - 1) / spec_sec : 0.0;
    if (out_plain_tok_s)
        *out_plain_tok_s = plain_tok_s;
    if (out_spec_tok_s)
        *out_spec_tok_s = spec_tok_s;

    const bool exact = (plain_ids == spec_ids);
    const double mean_accept = verify_calls > 0 ? double(spec_ids.size() - 1) / double(verify_calls) : 0.0;
    printf("spec_bench: tokens=%zu/%zu exact=%d verify_calls=%d drafted=%d hits=%d mean_accept=%.2f "
           "plain=%.2f tok/s spec=%.2f tok/s speedup=%.3fx\n",
           spec_ids.size(), plain_ids.size(), exact ? 1 : 0, verify_calls, total_drafted, total_draft_hits,
           mean_accept, plain_tok_s, spec_tok_s, plain_tok_s > 0 ? spec_tok_s / plain_tok_s : 0.0);
    if (!exact) {
        size_t n = std::min(plain_ids.size(), spec_ids.size());
        for (size_t i = 0; i < n; ++i) {
            if (plain_ids[i] != spec_ids[i]) {
                printf("spec_bench first token diff at %zu: plain=%d spec=%d\n", i, plain_ids[i], spec_ids[i]);
                break;
            }
        }
    }
    return exact;
}

static void print_vram_cards(const Cascade &m) {
    int prev = -1;
    (void)hipGetDevice(&prev);
    for (int d : m.devices()) {
        G9_CK(hipSetDevice(d));
        size_t free_b = 0, total_b = 0;
        G9_CK(hipMemGetInfo(&free_b, &total_b));
        printf("VRAM card %d free %zu total %zu bytes (%.2f / %.2f GiB free)\n", d, free_b, total_b,
               free_b / 1073741824.0, total_b / 1073741824.0);
    }
    if (prev >= 0)
        (void)hipSetDevice(prev);
}

struct ScopedEnvVar {
    std::string key;
    bool had = false;
    std::string prev;
    explicit ScopedEnvVar(const char *k) : key(k) {
        const char *v = getenv(k);
        if (v) {
            had = true;
            prev = v;
        }
    }
    void set(const char *v) {
        if (v)
            setenv(key.c_str(), v, 1);
        else
            unsetenv(key.c_str());
    }
    ~ScopedEnvVar() {
        if (had)
            setenv(key.c_str(), prev.c_str(), 1);
        else
            unsetenv(key.c_str());
    }
};

static double compute_kl(const std::vector<float> &ref, const std::vector<float> &act, double &max_abs_diff) {
    const int a = int(std::max_element(ref.begin(), ref.end()) - ref.begin());
    const int b = int(std::max_element(act.begin(), act.end()) - act.begin());
    double p = 0.0, q = 0.0, s = 0.0;
    max_abs_diff = 0.0;
    for (size_t j = 0; j < ref.size(); ++j) {
        const double u = double(ref[j]) - double(ref[size_t(a)]);
        const double v = double(act[j]) - double(act[size_t(b)]);
        p += std::exp(u);
        q += std::exp(v);
        s += std::exp(u) * (u - v);
        max_abs_diff = std::max(max_abs_diff, std::fabs(double(ref[j]) - double(act[j])));
    }
    return s / p + std::log(q / p);
}

static bool test_rsplit_check(GGUFFile &f, Text &tx, const std::vector<int32_t> &tokens, int ctxSize, int bench_steps,
                              int max_k, const std::string &devs_str, bool run_rotor4) {
    ScopedEnvVar e_split("G9_SPLIT");
    ScopedEnvVar e_rsplit("G9_RSPLIT");
    ScopedEnvVar e_graph("G9_CASCADE_GRAPH");
    ScopedEnvVar e_kv("G9_KV");

    const std::string init_kv = e_kv.had ? e_kv.prev : "f16";
    const int parity_steps = 32;

    std::vector<int32_t> ref_ids, rs_ids;
    std::vector<float> ref_logits0(CASCADE_N_VOCAB), rs_logits0(CASCADE_N_VOCAB);
    double split_plain = 0.0, split_spec = 0.0, split_greedy = 0.0;
    double rsplit_plain = 0.0, rsplit_spec = 0.0, rsplit_greedy = 0.0;

    auto run_greedy = [&](Cascade &m, std::vector<int32_t> &out_ids, std::vector<float> &out_l0, double &tok_s) {
        std::vector<float> logits(size_t(m.n_vocab()));
        m.reset();
        m.prefill(tokens);
        m.logits_to_host(logits.data());
        out_l0 = logits;
        out_ids.clear();
        // Warm up 1 graphed decode step before timing, or measure full sequence cleanly.
        auto t0 = Clock::now();
        for (int i = 0; i < parity_steps; ++i) {
            const int32_t id = int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
            out_ids.push_back(id);
            m.decode(id);
            m.logits_to_host(logits.data());
        }
        tok_s = double(parity_steps) / seconds(t0);
    };

    // Phase 1: Reference pipeline split (G9_SPLIT=<devs_str>).
    printf("=== Phase 1: Reference G9_SPLIT=%s (kv=%s) ===\n", devs_str.c_str(), init_kv.c_str());
    e_rsplit.set(nullptr);
    e_split.set(devs_str.c_str());
    e_graph.set("1");
    bool ok = true;
    {
        Cascade ref(f, ctxSize);
        print_vram_cards(ref);
        run_greedy(ref, ref_ids, ref_logits0, split_greedy);
        ok = bench_lookup_spec(ref, tx, bench_steps, max_k, &split_plain, &split_spec) && ok;
    }

    // Phase 2: Parallel tensor-split (G9_RSPLIT=<devs_str>).
    printf("\n=== Phase 2: Parallel G9_RSPLIT=%s (kv=%s) ===\n", devs_str.c_str(), init_kv.c_str());
    e_split.set(nullptr);
    e_rsplit.set(devs_str.c_str());
    e_graph.set("1");
    {
        Cascade rs(f, ctxSize);
        if (!rs.is_rsplit()) {
            printf("rsplit_check FAIL: expected is_rsplit() == true\n");
            return false;
        }
        printf("Cascade mode=rsplit ranks=%d rs_lm=%d kv=%s\n", rs.n_stages(), rs.rs_lm_sharded() ? 1 : 0,
               cascade_kv_name(rs.kv_type()));
        print_vram_cards(rs);

        run_greedy(rs, rs_ids, rs_logits0, rsplit_greedy);
        double max_abs_diff = 0.0;
        const double kl = compute_kl(ref_logits0, rs_logits0, max_abs_diff);
        int top1_hits = 0;
        for (int i = 0; i < parity_steps; ++i)
            top1_hits += (ref_ids[size_t(i)] == rs_ids[size_t(i)]);
        const bool parity_ok = std::isfinite(kl) && kl < 1e-4 && top1_hits == parity_steps;
        printf("rsplit_parity: top1=%d/%d KL=%.6g max_abs_diff=%.6g greedy_split=%.2f greedy_rsplit=%.2f tok/s "
               "(speedup=%.3fx)\n",
               top1_hits, parity_steps, kl, max_abs_diff, split_greedy, rsplit_greedy,
               split_greedy > 0 ? rsplit_greedy / split_greedy : 0.0);
        ok = parity_ok && ok;

        ok = compare(rs, tokens) && ok;
        ok = test_graph_parity(rs, tokens) && ok;
        ok = test_verify_n_bitexact(rs, tokens, max_k) && ok;
        ok = bench_lookup_spec(rs, tx, bench_steps, max_k, &rsplit_plain, &rsplit_spec) && ok;

        printf("rsplit_speedup: plain %.2f -> %.2f tok/s (%.3fx), spec %.2f -> %.2f tok/s (%.3fx)\n", split_plain,
               rsplit_plain, split_plain > 0 ? rsplit_plain / split_plain : 0.0, split_spec, rsplit_spec,
               split_spec > 0 ? rsplit_spec / split_spec : 0.0);
    }

    // Phase 3: G9_RSPLIT + G9_KV=rotor4 validation (unless already tested or disabled).
    if (run_rotor4 && init_kv != "rotor4") {
        printf("\n=== Phase 3: Parallel G9_RSPLIT=%s (kv=rotor4) ===\n", devs_str.c_str());
        e_split.set(nullptr);
        e_rsplit.set(devs_str.c_str());
        e_kv.set("rotor4");
        e_graph.set("1");
        {
            Cascade rs_r4(f, ctxSize);
            printf("Cascade mode=rsplit ranks=%d rs_lm=%d kv=%s\n", rs_r4.n_stages(), rs_r4.rs_lm_sharded() ? 1 : 0,
                   cascade_kv_name(rs_r4.kv_type()));
            print_vram_cards(rs_r4);
            ok = compare(rs_r4, tokens) && ok;
            ok = test_graph_parity(rs_r4, tokens) && ok;
            ok = test_verify_n_bitexact(rs_r4, tokens, max_k) && ok;
            ok = bench_lookup_spec(rs_r4, tx, bench_steps, max_k) && ok;
        }
    }

    printf("cascade3_rsplit_check=%s\n", ok ? "PASS" : "FAIL");
    return ok;
}

int main(int argc, char **argv) try {
    setbuf(stdout, nullptr);
    if (argc < 2) {
        fprintf(stderr,
                "usage:\n"
                "  %s <model.gguf>                         (state compare + llama.cpp KLD + rewind)\n"
                "  %s <model.gguf> <ctx_int>               (needle-in-a-haystack)\n"
                "  %s <model.gguf> --spec|--check-n [--ctx N] [--steps N] [--max-k K]\n"
                "  %s <model.gguf> --rsplit-check [--devs 0,1] [--ctx N] [--steps N] [--max-k K] [--no-rotor4]\n",
                argv[0], argv[0], argv[0], argv[0]);
        return 2;
    }

    const char *model_path = argv[1];
    bool spec_mode = false;
    bool rsplit_check_mode = false;
    bool run_rotor4 = true;
    bool needle_mode = false;
    std::string devs_str = "0,1";
    if (const char *rs_env = getenv("G9_RSPLIT"); rs_env && *rs_env)
        devs_str = rs_env;
    int ctxSize = 512;
    int bench_steps = 64;
    int max_k = Cascade::spec_max_cols;

    if (argc == 3 && argv[2][0] != '-') {
        needle_mode = true;
        ctxSize = std::stoi(argv[2]);
    } else {
        for (int i = 2; i < argc; ++i) {
            if (!strcmp(argv[i], "--spec") || !strcmp(argv[i], "--check-n")) {
                spec_mode = true;
                if (ctxSize == 512)
                    ctxSize = 1024;
            } else if (!strcmp(argv[i], "--rsplit-check")) {
                rsplit_check_mode = true;
                if (ctxSize == 512)
                    ctxSize = 1024;
            } else if (!strcmp(argv[i], "--devs") && i + 1 < argc) {
                devs_str = argv[++i];
            } else if (!strcmp(argv[i], "--no-rotor4")) {
                run_rotor4 = false;
            } else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) {
                ctxSize = std::stoi(argv[++i]);
            } else if (!strcmp(argv[i], "--steps") && i + 1 < argc) {
                bench_steps = std::stoi(argv[++i]);
            } else if (!strcmp(argv[i], "--max-k") && i + 1 < argc) {
                max_k = std::stoi(argv[++i]);
            } else {
                fprintf(stderr, "unknown option: %s\n", argv[i]);
                return 2;
            }
        }
    }

    GGUFFile f;
    f.open(model_path);
    Text tx(model_path);
    auto tokens = tx.tokenize("The capital of France is", true, true);

    if (rsplit_check_mode)
        return test_rsplit_check(f, tx, tokens, ctxSize, bench_steps, max_k, devs_str, run_rotor4) ? 0 : 1;

    Cascade m(f, ctxSize);

    if (needle_mode)
        return needle(m, tx, ctxSize);

    if (spec_mode) {
        printf("Cascade mode=%s stages=%d rs_lm=%d kv=%s devices=", m.is_rsplit() ? "rsplit" : "split", m.n_stages(),
               m.rs_lm_sharded() ? 1 : 0, cascade_kv_name(m.kv_type()));
        auto devs = m.devices();
        for (size_t i = 0; i < devs.size(); ++i)
            printf("%s%d", i ? "," : "", devs[i]);
        auto cts = m.cuts();
        if (!cts.empty()) {
            printf(" cuts=");
            for (size_t i = 0; i < cts.size(); ++i)
                printf("%s%d", i ? "," : "", cts[i]);
        }
        printf("\n");
        print_vram_cards(m);

        bool ok = true;
        ok = compare(m, tokens) && ok;
        ok = test_graph_parity(m, tokens) && ok;
        ok = test_verify_n_bitexact(m, tokens, max_k) && ok;
        ok = bench_lookup_spec(m, tx, bench_steps, max_k) && ok;
        printf("cascade3_spec_suite=%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }

    if (!compare(m, tokens))
        return 3;
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts = false; // Keep the reference file-backed on 32 GiB hosts.
    auto model = llama_model_load_from_file(model_path, mp);
    if (!model)
        return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_threads = cp.n_threads_batch = 8;
    auto ctx = llama_init_from_model(model, cp);
    if (!ctx)
        return 2;

    print_vram_cards(m);
    fflush(stdout);
    std::vector<float> gpu(m.n_vocab()), initial;
    double sum = 0;
    int hits = 0;
    for (int i = 0; i < 8; i++) {
        auto batch = llama_batch_get_one(tokens.data(), tokens.size());
        if (llama_decode(ctx, batch))
            return 2;
        auto cpu = llama_get_logits_ith(ctx, -1);
        m.prefill(tokens);
        m.logits_to_host(gpu.data());
        if (!i)
            initial = gpu;
        int a = int(std::max_element(cpu, cpu + gpu.size()) - cpu),
            b = int(std::max_element(gpu.begin(), gpu.end()) - gpu.begin());
        double p = 0, q = 0, s = 0;
        for (size_t j = 0; j < gpu.size(); j++) {
            double u = double(cpu[j]) - cpu[a], v = double(gpu[j]) - gpu[b];
            p += exp(u);
            q += exp(v);
            s += exp(u) * (u - v);
        }
        double kl = s / p + log(q / p);
        if (!std::isfinite(kl))
            return 2;
        printf("step %d cpu %d gpu %d KL %.10g\n", i, a, b, kl);
        fflush(stdout);
        sum += kl;
        hits += a == b;
        tokens = {a};
    }
    auto start = Clock::now();
    for (int i = 0; i < 16; i++) {
        int id = int(std::max_element(gpu.begin(), gpu.end()) - gpu.begin());
        m.decode(id);
        m.logits_to_host(gpu.data());
    }
    printf("greedy_decode=%.3f tok/s\n", 16 / seconds(start));
    m.rewind(tx.tokenize("The capital of France is", true, true).size());
    m.logits_to_host(gpu.data());
    printf("top1 %d/8 mean_KL %.10g rewind_equal %d\n", hits, sum / 8, gpu == initial);
    llama_free(ctx);
    llama_model_free(model);
    return gpu != initial || hits != 8;
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 2;
}
