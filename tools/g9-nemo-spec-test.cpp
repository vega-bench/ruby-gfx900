// g9-nemo-spec-test MODEL.gguf [--mtp-file mtp-NemoChonk-*.gguf] [--prompt TEXT | --prompt-file F] [--raw] [--n-gen N] [--ctx N]
//                   [--depth D] [--width K] [--stress N] [--seed S]
// NemoChonk's speculative decoding against plain decode(), greedy, on the cards (G9_RSPLIT=0,1: two). Without a prompt: two built-in
// ones, a file to write out again (copies) and prose (none). For each prompt:
//   plain   decode() token by token: the reference ids and a hash of every step's logits; once more: is plain decode itself repeatable
//   stress  verify_n of widths 1 .. K on the reference text with a wrong token put in at a random place, so that every accepted count
//           is seen, then commit_verify: the logits of each kept row against plain decode's, by bits (this covers sampled replies too)
//   lookup  drafts copied from the context (LookupTrail; numbered lines also without their numbers: G9_LOOKUP_STRIP, 0: off)
//   mtp     the MTP block's drafts, mtp+lookup: a copy when there is one, else the block's (both with --mtp-file)
// Prints diffs, acceptance by draft position and tok/s (a mode's second run: the first one captures its graphs). Exit code 1: a diff.
#include "config.h"
#include "fit.h"
#include "gguf_file.h"
#include "nemochonk.h"
#include "spec_ctl.h"
#include "text.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace g9;
using clk = std::chrono::steady_clock;

static double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }

static uint64_t hash_row(const std::vector<float> & v) {
    uint64_t h = 1469598103934665603ull;
    for (float f : v) { uint32_t u; memcpy(&u, &f, 4); h = (h ^ u) * 1099511628211ull; }
    return h;
}

// The numbered runs of a prompt ("  12<arrow>text" or "    12<tab>text", 3 or more lines) without their numbers, -1 between two:
// the part of g9-server's lookup_strip() this test's prompts need
static std::vector<int32_t> strip_numbers(const Text & tx, const std::string & s) {
    std::vector<int32_t> alt;
    const char * e = getenv("G9_LOOKUP_STRIP");
    if (e && atoi(e) == 0) return alt;
    static const std::string arrow = "\xe2\x86\x92";   // U+2192
    std::string seg, line;
    int nl = 0;
    long prev = -2;
    auto flush = [&] {
        if (nl >= 3) {
            const std::vector<int32_t> v = tx.tokenize(seg, false, false);
            if (!alt.empty()) alt.push_back(-1);
            alt.insert(alt.end(), v.begin(), v.end());
        }
        seg.clear(); nl = 0; prev = -2;
    };
    std::istringstream in(s);
    while (std::getline(in, line)) {
        const size_t k = line.find_first_not_of(' ');
        size_t d = k == std::string::npos ? 0 : line.find_first_not_of("0123456789", k), body = 0;
        if (k != std::string::npos && d != std::string::npos && d > k && d - k <= 9) {
            if (line.compare(d, arrow.size(), arrow) == 0) body = d + arrow.size();
            else if (line[d] == '\t') body = d + 1;
        }
        const long num = body ? atol(line.c_str() + k) : -1;
        if (num < 0 || num != prev + 1) flush();
        if (num < 0) continue;
        if (nl++) seg += '\n';
        seg += line.substr(body);
        prev = num;
    }
    flush();
    return alt;
}

struct Stats {
    double sec = 0;
    long passes = 0, plain = 0;                   // verify passes, plain decode steps
    long lk_n = 0, lk_dr = 0, lk_acc = 0;         // lookups taken, their drafts, the accepted ones
    long d_n[NEMO_SPEC_COLS] = {}, d_acc[NEMO_SPEC_COLS] = {};   // MTP drafts and accepted ones by position
};

struct Test {
    NemoChonk & m;
    const std::vector<int32_t> & prompt;
    int n_gen;
    LookupIndex alt;

    int32_t start() {
        m.reset();
        m.forward(prompt.data(), (int) prompt.size(), true);
        return best();
    }
    int32_t best() { int32_t id; float v; m.topk_to_host(1, &id, &v); return id; }

    // out[i]: token i of the reply; hs[i]: the logits it was taken from
    std::vector<int32_t> plain(double & sec, std::vector<uint64_t> * hs) {
        std::vector<float> lg(hs ? m.n_vocab() : 0);
        auto note = [&] { if (hs) { m.logits_to_host(lg.data()); hs->push_back(hash_row(lg)); } };
        std::vector<int32_t> out{start()};
        note();
        const auto t0 = clk::now();
        while ((int) out.size() < n_gen) { m.decode(out.back()); out.push_back(best()); note(); }
        sec = since(t0);
        return out;
    }

    std::vector<int32_t> spec(bool lookup, bool mtp, int depth, int width, Stats & S) {
        std::vector<int32_t> out{start()};
        LookupIndex ix;
        ix.extend(prompt);
        LookupTrail trail;
        const int np = (int) prompt.size();
        auto h = [&](int i) { return i < np ? prompt[i] : out[i - np]; };
        const auto t0 = clk::now();
        while ((int) out.size() < n_gen) {
            int32_t t[NEMO_SPEC_COLS], am[NEMO_SPEC_COLS];
            const int room = std::min(width - 1, n_gen - (int) out.size() - 1), n = np + (int) out.size();
            t[0] = out.back();
            int nd = 0;
            bool lk = false;
            if (lookup) {
                while ((int) ix.tok.size() < n - 1) ix.push(h((int) ix.tok.size()));
                if (room > 0) lk = trail.offer(ix, alt, h, n, t + 1, room, nd) > 0;
                if (!lk) nd = 0;
            }
            if (!lk && mtp && room > 0) nd = m.mtp_draft(t[0], std::min(depth, room), t + 1, nullptr);
            if (nd == 0) { m.decode(t[0]); out.push_back(best()); ++S.plain; continue; }
            m.verify_n(t, nd + 1);
            m.verify_argmax(am);
            int a = 0;   // drafts accepted
            while (a < nd && t[a + 1] == am[a]) ++a;
            m.commit_verify(a + 1);
            out.insert(out.end(), t + 1, t + 1 + a);
            out.push_back(am[a]);
            ++S.passes;
            if (lk) { ++S.lk_n; S.lk_dr += nd; S.lk_acc += a; }
            else for (int k = 0; k < nd; ++k) { ++S.d_n[k]; S.d_acc[k] += k < a; }
        }
        S.sec = since(t0);
        return out;
    }

    // ref / hs: plain()'s. Wrong logits rows (their hash), of `rows` compared
    int stress(const std::vector<int32_t> & ref, const std::vector<uint64_t> & hs, int width, uint32_t seed, bool mtp, long & rows) {
        std::mt19937 rng(seed);
        std::vector<float> lg(m.n_vocab());
        int bad = 0, i = 0, widths[NEMO_SPEC_COLS + 1] = {};
        start();
        while (i + 1 < (int) ref.size()) {   // ref[i] is the pending token
            int32_t t[NEMO_SPEC_COLS], am[NEMO_SPEC_COLS], md[3];
            const int K = std::min<int>(1 + (int) (rng() % (uint32_t) width), (int) ref.size() - 1 - i);
            const int wrong = 1 + (int) (rng() % (uint32_t) (K + 1));   // K, K + 1: every draft is right
            for (int k = 0; k < K; ++k) t[k] = ref[i + k];
            if (wrong < K) t[wrong] = (t[wrong] + 1 + (int32_t) (rng() % 1000u)) % m.n_vocab();
            if (mtp && rng() % 2u) m.mtp_draft(t[0], 3, md, nullptr);   // it must leave the trunk alone
            if (K == 1 && rng() % 2u) {   // a plain step between two passes
                m.decode(t[0]);
                m.logits_to_host(lg.data());
                bad += hash_row(lg) != hs[i + 1]; ++rows; ++i;
                continue;
            }
            m.verify_n(t, K);
            m.verify_argmax(am);
            const int a = std::min(wrong, K);
            for (int k = 0; k < a; ++k) {
                m.verify_logits_to_host(k, lg.data());
                const bool ok = hash_row(lg) == hs[i + 1 + k] && am[k] == ref[i + 1 + k];
                if (!ok && bad < 5) fprintf(stderr, "  stress: token %d (column %d of %d, %d kept) differs from plain decode\n", i + 1 + k, k, K, a);
                bad += !ok; ++rows;
            }
            m.commit_verify(a);
            ++widths[K];
            i += a;
        }
        fprintf(stderr, "  stress: passes by width");
        for (int k = 1; k <= width; ++k) fprintf(stderr, " %d", widths[k]);
        fprintf(stderr, "\n");
        return bad;
    }
};

static int diffs(const std::vector<int32_t> & a, const std::vector<int32_t> & b, const char * what) {
    int n = (int) std::max(a.size(), b.size()) - (int) std::min(a.size(), b.size()), first = -1;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) if (a[i] != b[i]) { ++n; if (first < 0) first = (int) i; }
    if (first >= 0) fprintf(stderr, "  %s: first diff at token %d: %d, plain decode %d\n", what, first, b[first], a[first]);
    return n;
}

static std::string builtin_edit() {
    static const char * src[] = {"import json", "import sys", "", "def load_config(path):", "    with open(path) as handle:", "        return json.load(handle)", "",
        "def merge(base, extra):", "    result = dict(base)", "    for key, value in extra.items():", "        if isinstance(value, dict) and isinstance(result.get(key), dict):",
        "            result[key] = merge(result[key], value)", "        else:", "            result[key] = value", "    return result", "", "def main():",
        "    base = load_config(sys.argv[1])", "    for path in sys.argv[2:]:", "        base = merge(base, load_config(path))",
        "    print(json.dumps(base, indent=2, sort_keys=True))", "", "if __name__ == \"__main__\":", "    main()"};
    std::string s = "Here is merge.py as a Read tool shows it, with line numbers:\n\n";
    int n = 0;
    for (const char * l : src) { char b[32]; snprintf(b, sizeof b, "%6d\xe2\x86\x92", ++n); s += b; s += l; s += '\n'; }
    return s + "\nWrite the whole file out again without the line numbers, and rename load_config to read_config. Reply with one code block only.";
}

int main(int argc, char ** argv) {
    std::string model, mtp_file, text;
    bool raw = false;
    int n_gen = 256, n_ctx = 0, depth = 3, width = NEMO_SPEC_COLS, n_stress = -1;
    uint32_t seed = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(2); }
            return argv[++i];
        };
        if (a == "--mtp-file") mtp_file = next();
        else if (a == "--prompt") text = next();
        else if (a == "--prompt-file") {
            const char * p = next();
            std::ifstream in(p, std::ios::binary);
            if (!in) { fprintf(stderr, "cannot read %s\n", p); return 2; }
            std::ostringstream o; o << in.rdbuf(); text = o.str();
        }
        else if (a == "--raw") raw = true;
        else if (a == "--n-gen") n_gen = atoi(next());
        else if (a == "--ctx") n_ctx = atoi(next());
        else if (a == "--depth") depth = atoi(next());
        else if (a == "--width") width = atoi(next());
        else if (a == "--stress") n_stress = atoi(next());
        else if (a == "--seed") seed = (uint32_t) strtoul(next(), nullptr, 10);
        else if (a[0] != '-' && model.empty()) model = a;
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (model.empty() || n_gen < 2 || width < 2 || width > NEMO_SPEC_COLS || depth < 1 || depth >= width) {
        fprintf(stderr, "usage: g9-nemo-spec-test MODEL.gguf [--mtp-file F] [--prompt TEXT | --prompt-file F] [--raw] [--n-gen N >= 2] [--ctx N]\n"
                        "       [--depth D < K] [--width K 2..%d] [--stress N tokens, 0: skip] [--seed S]\n", NEMO_SPEC_COLS);
        return 2;
    }
    try {
        Text tx(model);
        GGUFFile f;
        f.open(model);
        const ModelConfig mc = load_config(f);
        if (mc.arch != Arch::NEMOCHONK) throw std::runtime_error("not a NemoChonk model: " + f.arch());
        std::vector<std::string> texts;
        if (!text.empty()) texts = {text};
        else texts = {builtin_edit(), "Explain in a few paragraphs why the sky is blue at noon and red at sunset."};
        std::vector<std::vector<int32_t>> prompts;
        int longest = 0;
        for (auto & s : texts) {
            prompts.push_back(raw ? tx.tokenize(s, true, false) : tx.chat_tokens({{"user", s}}, true, false));
            longest = std::max(longest, (int) prompts.back().size());
        }
        NemoOptions o;
        o.n_ctx = std::max({n_ctx, longest + n_gen + 32, 4096});
        o.n_ubatch = fit_nemo_ubatch();
        o.mtp_path = mtp_file;
        o.spec_max = width;
        NemoChonk m(f, mc.nemo, o);

        int bad = 0;
        for (size_t p = 0; p < prompts.size(); ++p) {
            fprintf(stderr, "\n== prompt %zu: %zu tokens, %d generated (positions %s the indexer's top %d)\n", p + 1, prompts[p].size(), n_gen,
                    (int) prompts[p].size() + n_gen > mc.nemo.idx_topk ? "past" : "within", mc.nemo.idx_topk);
            Test T{m, prompts[p], n_gen, {}};
            T.alt.sync(strip_numbers(tx, texts[p]));
            std::vector<uint64_t> h1, h2;
            double sec = 0, dummy = 0;
            const std::vector<int32_t> ref = T.plain(dummy, &h1);
            const int d0 = diffs(ref, T.plain(dummy, &h2), "plain again");
            int dh = 0;
            for (size_t i = 0; i < h1.size(); ++i) dh += h1[i] != h2[i];
            const int d1 = diffs(ref, T.plain(sec, nullptr), "plain, timed");
            const double tps = (n_gen - 1) / sec;
            printf("prompt %zu plain        %d/%d token diffs, %d/%d logits rows differ between two runs   %.1f tok/s\n", p + 1, d0 + d1, n_gen, dh, n_gen, tps);
            bad += d0 + d1 + dh;

            const int ns = n_stress < 0 ? n_gen : std::min(n_stress, n_gen);
            if (ns >= 2) {
                long rows = 0;
                const int b = T.stress({ref.begin(), ref.begin() + ns}, h1, width, seed, m.has_mtp(), rows);
                printf("prompt %zu stress       %d/%ld logits rows differ from plain decode (bits)\n", p + 1, b, rows);
                bad += b;
            }
            struct Mode { const char * name; bool lk, mtp; };
            for (const Mode & M : {Mode{"lookup", true, false}, Mode{"mtp", false, true}, Mode{"mtp+lookup", true, true}}) {
                if (M.mtp && !m.has_mtp()) continue;
                int d = 0;
                Stats S;
                for (int it = 0; it < 2; ++it) { S = Stats(); d += diffs(ref, T.spec(M.lk, M.mtp, depth, width, S), M.name); }
                bad += d;
                const double ts = (n_gen - 1) / S.sec;
                printf("prompt %zu %-12s %d/%d token diffs   %.1f tok/s (%.2fx)   %ld passes + %ld plain steps", p + 1, M.name, d, 2 * n_gen, ts, ts / tps, S.passes, S.plain);
                if (S.lk_n) printf(", lookup %ld/%ld accepted in %ld", S.lk_acc, S.lk_dr, S.lk_n);
                for (int k = 0; k < NEMO_SPEC_COLS && S.d_n[k]; ++k) printf(", d%d %.1f%% (%ld/%ld)", k, 100.0 * (double) S.d_acc[k] / (double) S.d_n[k], S.d_acc[k], S.d_n[k]);
                printf("\n");
            }
            fflush(stdout);
        }
        printf("%s\n", bad ? "FAIL" : "PASS");
        return bad ? 1 : 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "g9-nemo-spec-test: %s\n", e.what());
        return 1;
    }
}
