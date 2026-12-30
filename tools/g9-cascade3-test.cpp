#include "../src/models/nemotron-cascade3/cascade.h"
#include "llama.h"
#include "text.h"
#include <algorithm>
#include <chrono>
#include <cmath>
using namespace g9;
namespace g9 {
struct CascadeFixture {
    static std::vector<char> snapshot(const Cascade &m) {
        // Only initialized rows are live. Compare them byte for byte, including
        // all recurrent state, conv history and final logits.
        size_t rowBytes = m.history.size() * 1024;
        std::vector<char> bytes(m.state.n + 6 * rowBytes + 4 * m.n_vocab());
        char *p = bytes.data();
        auto append = [&](const void *src, size_t n) {
            G9_CK(hipMemcpy(p, src, n, hipMemcpyDeviceToHost));
            p += n;
        };
        append(m.state.p, m.state.n);
        for (int i = 0; i < 6; i++)
            append(m.kv.as<char>() + size_t(i) * m.capacity * 1024, rowBytes);
        append(m.work.p, 4 * m.n_vocab());
        return bytes;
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
    G9_CK(hipDeviceSynchronize());
    double bat = seconds(t);
    auto ref = CascadeFixture::snapshot(m);
    m.reset();
    t = Clock::now();
    for (auto id : input)
        m.decode(id);
    G9_CK(hipDeviceSynchronize());
    double serial = seconds(t);
    auto actual = CascadeFixture::snapshot(m);
    bool exact = ref == actual;
    if (!exact) {
        size_t first = std::mismatch(ref.begin(), ref.end(), actual.begin()).first - ref.begin();
        printf("first state mismatch byte %zu of %zu, batched %d sequential %d\n", first, ref.size(), ref[first],
               actual[first]);
        for (int l = 0; l < 23; l++) {
            size_t start = l * 4 * (4096 * 128 + 6144 * 3);
            int changed = 0;
            for (size_t j = start; j < start + 4 * (4096 * 128 + 6144 * 3); j++)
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
        G9_CK(hipDeviceSynchronize());
        printf("prefill %zu in %.2f s\n", end, seconds(start));
    }
    std::string reply;
    for (int j = 0; j < 16; j++) {
        m.logits_to_host(row.data());
        int id = std::max_element(row.begin(), row.end()) - row.begin();
        if (tx.is_eog(id))
            break;
        reply += tx.piece(id);
        m.decode(id);
    }
    bool ok = reply.find("COBALT-7391") != std::string::npos;
    printf("needle_match=%d reply=%s\n", ok, reply.c_str());
    return ok ? 0 : 1;
}
int main(int argc, char **argv) try {
    setbuf(stdout, nullptr);
    if (argc != 2 && argc != 3)
        return 2;
    GGUFFile f;
    f.open(argv[1]);
    Text tx(argv[1]);
    auto tokens = tx.tokenize("The capital of France is", true, true);
    int ctxSize = argc == 3 ? std::stoi(argv[2]) : 512;
    Cascade m(f, ctxSize);
    if (argc == 3)
        return needle(m, tx, ctxSize);
    if (!compare(m, tokens))
        return 3;
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts = false; // Keep the reference file-backed on 32 GiB hosts.
    auto model = llama_model_load_from_file(argv[1], mp);
    if (!model)
        return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_threads = cp.n_threads_batch = 8;
    auto ctx = llama_init_from_model(model, cp);
    if (!ctx)
        return 2;

    size_t free, total;
    G9_CK(hipMemGetInfo(&free, &total));
    printf("VRAM free %zu total %zu bytes\n", free, total);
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
        int a = std::max_element(cpu, cpu + gpu.size()) - cpu,
            b = std::max_element(gpu.begin(), gpu.end()) - gpu.begin();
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
        int id = std::max_element(gpu.begin(), gpu.end()) - gpu.begin();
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
