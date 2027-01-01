// g9-gemma4-test MODEL.gguf: the engine against itself (llama.cpp is g9-kld's part). A prompt read in passes must leave the
// logits and the cache that one token at a time leaves, past the point where the sliding window's ring wraps; and a state put back
// from a checkpoint must go on to the same logits. The first holds for the decode kernels, so it runs with G9_GEMMA_GEMM=0; the
// batched matmuls of the default round otherwise, and g9-kld --prefill judges them.
#include "gemma4.h"
#include "text.h"
#include "config.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <memory>
#include <vector>

using namespace g9;

namespace g9 {
struct Gemma4Fixture {
    // the live rows: every global row below n_past, the window of the sliding layers, by position
    static std::vector<char> rows(const Gemma4 & m) {
        std::vector<char> all(m.rings.n), out;
        G9_CK(hipDeviceSynchronize());
        G9_CK(hipMemcpy(all.data(), m.rings.p, all.size(), hipMemcpyDeviceToHost));
        const int R = Gemma4::ring_rows(m.c), first = std::max(0, m.past - m.c.n_swa + 1);
        size_t at = 0;
        for (int i = 0; i < m.c.n_layer; ++i) {
            if (!m.c.is_swa[i]) continue;
            const size_t w = (size_t) m.c.kv_width(i) * 2;
            for (int kv = 0; kv < 2; ++kv, at += R * w)
                for (int p = first; p < m.past; ++p) out.insert(out.end(), &all[at + (p % R) * w], &all[at + (p % R) * w] + w);
        }
        at = 0;
        for (int i = 0; i < m.c.n_layer; ++i) {
            if (m.c.is_swa[i]) continue;
            const size_t w = (size_t) m.c.kv_width(i) * 2, wide = (size_t) Gemma4::cache_width(m.c, i) * 2;
            std::vector<char> all(wide * m.past);
            for (int kv = 0; kv < 2; ++kv, at += wide * m.capacity) {
                G9_CK(hipMemcpy(all.data(), m.kv.as<char>() + at, all.size(), hipMemcpyDeviceToHost));
                for (int p = 0; p < m.past; ++p) out.insert(out.end(), &all[p * wide], &all[p * wide] + w);
            }
        }
        return out;
    }
};
} // namespace g9

int main(int argc, char ** argv) try {
    if (argc != 2 && argc != 4) { fprintf(stderr, "usage: g9-gemma4-test MODEL.gguf [TEXT N]\n"); return 2; }
    GGUFFile f;
    f.open(argv[1]);
    const ModelConfig mc = load_config(f);
    if (mc.arch != Arch::GEMMA4) throw std::runtime_error("not a Gemma 4 file");
    printf("%s\n", mc.summary().c_str());
    Text tx(argv[1]);
    const auto seed = tx.tokenize("The harbour was quiet that morning, and nobody on the quay had seen the ferry leave.\n", false, false);
    if (argc == 4) {
        // the batched prompt passes (fp16 attention) against the decode kernels: N tokens of the text read by each, then the logits of
        // the next 64. For contexts longer than a kldbase file can hold
        std::ifstream in(argv[2]);
        std::stringstream ss;
        ss << in.rdbuf();
        const auto t = tx.tokenize(ss.str(), true, false);
        const int n = std::stoi(argv[3]), more = 64, V = mc.gemma.n_vocab;
        if ((int) t.size() < n + more) throw std::runtime_error("the text has " + std::to_string(t.size()) + " tokens");
        std::vector<float> row[2];
        for (int wide = 0; wide < 2; ++wide) {
            setenv("G9_GEMMA_GEMM", wide ? "1" : "0", 1);
            Gemma4 m(f, mc.gemma, n + 2 * more);
            row[wide].resize((size_t) more * V);
            m.prefill(std::vector<int32_t>(t.begin(), t.begin() + n));
            for (int i = 0; i < more; ++i) { m.decode(t[n + i]); m.logits_to_host(&row[wide][(size_t) i * V]); }
        }
        double sum = 0;
        int same = 0;
        for (int i = 0; i < more; ++i) {
            const float * p = &row[0][(size_t) i * V], * q = &row[1][(size_t) i * V];
            const int a = int(std::max_element(p, p + V) - p), b = int(std::max_element(q, q + V) - q);
            double sp = 0, sq = 0, k = 0;
            for (int j = 0; j < V; ++j) { sp += std::exp(double(p[j] - p[a])); sq += std::exp(double(q[j] - q[b])); }
            for (int j = 0; j < V; ++j) { const double u = p[j] - p[a], v = q[j] - q[b]; k += std::exp(u) / sp * (u - v - std::log(sp) + std::log(sq)); }
            sum += k;
            same += a == b;
        }
        printf("after %d tokens: batched passes against the decode kernels, mean KLD %.6f, same top %d of %d\n", n, sum / more, same, more);
        return 0;
    }
    setenv("G9_GEMMA_GEMM", "0", 1);
    Gemma4 m(f, mc.gemma, 4096);
    int bad = 0;
    std::vector<float> a(m.n_vocab()), b(m.n_vocab());
    // one pass, a pass and a bit, past the window, past the ring
    for (int n : {5, Gemma4::narrow, Gemma4::narrow + 9, Gemma4::ring_rows(mc.gemma) + 17}) {
        std::vector<int32_t> t;
        for (int i = 0; i < n; ++i) t.push_back(seed[i % seed.size()]);
        const auto t0 = std::chrono::steady_clock::now();
        m.reset();
        m.prefill(t);
        m.logits_to_host(a.data());
        const auto t1 = std::chrono::steady_clock::now();
        const auto ra = Gemma4Fixture::rows(m);
        const auto t2 = std::chrono::steady_clock::now();
        m.reset();
        for (int32_t x : t) m.decode(x);
        m.logits_to_host(b.data());
        const auto t3 = std::chrono::steady_clock::now();
        const auto rb = Gemma4Fixture::rows(m);
        const bool same = a == b, rows = ra == rb;
        bad += !same + !rows;
        printf("%5d tokens: logits %s, cache %s; in passes %.1f tok/s, one by one %.1f tok/s\n", n, same ? "equal" : "DIFFER", rows ? "equal" : "DIFFER",
               n / std::chrono::duration<double>(t1 - t0).count(), n / std::chrono::duration<double>(t3 - t2).count());
    }
    // a checkpoint of the ring at 1500 tokens, 300 others read over it, then back
    std::vector<int32_t> t;
    for (int i = 0; i < 1500; ++i) t.push_back(seed[i % seed.size()]);
    m.reset();
    m.prefill(t);
    G9_CK(hipStreamSynchronize(m.stream()));
    const StateRegion s = m.state_regions()[0];
    std::vector<char> save(s.bytes);
    G9_CK(hipMemcpy(save.data(), s.dev, s.bytes, hipMemcpyDeviceToHost));
    m.decode(seed[0]);
    m.logits_to_host(a.data());
    m.prefill(std::vector<int32_t>(300, seed[1]));
    G9_CK(hipStreamSynchronize(m.stream()));
    G9_CK(hipMemcpy(s.dev, save.data(), s.bytes, hipMemcpyHostToDevice));
    m.resume(1500);
    m.decode(seed[0]);
    m.logits_to_host(b.data());
    printf("checkpoint: logits %s\n", a == b ? "equal" : "DIFFER");
    bad += a != b;
    // a check of n tokens has decode()'s logits in every column, and keeping fewer leaves decode()'s state
    const int V = m.n_vocab();
    const std::vector<int32_t> all = t;
    for (int n : {2, 5, Gemma4::few}) {
        t.assign(all.begin(), all.begin() + (n == Gemma4::few ? mc.gemma.n_swa + 60 : 100 * n));   // the last one past the window
        std::vector<std::vector<float>> want(n + 1, std::vector<float>(V));
        m.reset();
        m.prefill(t);
        for (int i = 0; i <= n; ++i) { m.decode(seed[(3 * i + 1) % seed.size()]); m.logits_to_host(want[i].data()); }
        m.reset();
        m.prefill(t);
        std::vector<int32_t> col;
        for (int i = 0; i < n; ++i) col.push_back(seed[(3 * i + 1) % seed.size()]);
        m.check(col.data(), n);
        int same = 0;
        for (int i = 0; i < n; ++i) { m.logits_to_host(b.data(), i); same += b == want[i]; }
        m.keep(n / 2);
        m.decode(col[n / 2]);
        m.logits_to_host(b.data());
        const bool back = b == want[n / 2];
        int32_t id; float v;
        m.topk(1, 1, &id, &v);
        bool top = id == int(std::max_element(b.begin(), b.end()) - b.begin());
        std::vector<int32_t> by(V), got(64);
        std::vector<float> gv(64);
        for (int i = 0; i < V; ++i) by[i] = i;
        std::partial_sort(by.begin(), by.begin() + 64, by.end(), [&](int x, int y) { return b[x] > b[y] || (b[x] == b[y] && x < y); });
        for (int K : {20, 64}) { m.topk(1, K, got.data(), gv.data()); top = top && std::equal(by.begin(), by.begin() + K, got.begin()) && gv[K - 1] == b[by[K - 1]]; }
        printf("check of %d: %d columns equal, after keep(%d) %s, top-k %s\n", n, same, n / 2, back ? "equal" : "DIFFER", top ? "right" : "WRONG");
        bad += same != n || !back || !top;
    }
    printf("%s\n", bad ? "FAIL" : "PASS");
    return bad != 0;
} catch (const std::exception & e) {
    fprintf(stderr, "g9-gemma4-test: %s\n", e.what());
    return 2;
}
