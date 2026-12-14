// g9-gen MODEL.gguf [-p PROMPT] [--chat] [--no-think] [-n N] [--temp T] [--top-k K] [--top-p P] [--seed S] [--ctx N] [--show-prompt]
// Generate text with our engine (plain decode graph). --chat wraps PROMPT as a user turn with the model's template.
// Prints prefill and decode speed (prefill is token-at-a-time until the prefill GEMM lands).
#include "gguf_file.h"
#include "config.h"
#include "qwen35.h"
#include "inkling.h"
#include "text.h"
#include "fit.h"
#include "mtp_head.h"
#include "spec_ctl.h"
#include "dfl_ctl.h"
#include "vision.h"
#include "chat.h"
#include <fstream>
#include <sstream>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <string>
#include <vector>
#include <hip/hip_runtime.h>
#include <cmath>
#include <algorithm>
#include <cstdlib>

using namespace g9;
using clk = std::chrono::steady_clock;

// --check-pf: decode() logits of every prompt position vs the batched prefill's (Qwen: prefill(all_logits); Inkling:
// forward(all) chunks): mean / max KLD(decode || prefill) and the same-top-1 share. Different arithmetic (fp16 GEMM vs
// q8_1 matvecs), so not bit for bit: a broken prefill kernel shows as a KLD far above the calibrated level.
static int check_pf(const std::vector<std::vector<float>> & la, const std::vector<float> & all, int V) {
    double s = 0, mx = 0; int same = 0;
    const int P = (int) la.size();
    for (int j = 0; j < P; ++j) {
        const float * a = la[j].data(), * b = all.data() + (size_t) j * V;
        double ma = -1e30, mb = -1e30; int ia = 0, ib = 0;
        for (int v = 0; v < V; ++v) { if (a[v] > ma) { ma = a[v]; ia = v; } if (b[v] > mb) { mb = b[v]; ib = v; } }
        double za = 0, zb = 0;
        for (int v = 0; v < V; ++v) { za += std::exp(a[v] - ma); zb += std::exp(b[v] - mb); }
        const double la_ = std::log(za), lb_ = std::log(zb);
        double k = 0;
        for (int v = 0; v < V; ++v) {
            const double pa = a[v] - ma - la_, pb = b[v] - mb - lb_;
            k += std::exp(pa) * (pa - pb);
        }
        if (!std::isfinite(k)) k = 1e30;
        s += k; mx = std::max(mx, k); same += ia == ib;
    }
    const double mean = P ? s / P : 1e30, top = P ? 100.0 * same / P : 0;
    // a sanity check, not a quality gate: decode (mv, f32 activations) and batched prefill (MMQ, q8_1 activations) differ by
    // quantisation noise (Qwen4 UD-Q4_K_XL unsliced: mean 0.031, same top 89.8 %; a 20-layer Qwen3.8 slice: 0.10, 67.7 %).
    // A wrong layout or a broken kernel gives garbage, far past these bounds. Quality is the KLD gate in tests/.
    const bool ok = P > 0 && mean <= 0.25 && top >= 50.0;
    printf("check-pf: %d positions, mean KLD %.6f, max %.6f, same top %.1f %% -> %s\n", P, mean, mx, top, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g9-gen MODEL.gguf [-p PROMPT] [--chat] [--no-think] [-n N] [--temp T] ...\n"); return 1; }
    std::string prompt = "The capital of France is";
    bool chat = false, think = true, show = false;
    int n_gen = 128, n_ctx = 4096, mtp_d = -1;   // -1: not given (the head file's depth, else off); -2: --mtp auto
    bool check_n = false, check_pf_ = false;
    float mtp_gap = -1;
    int draft_vocab = -1;
    std::string mtp_file, image, mmproj, dflash;
    int depth = 0, pp = 0, batch = 0;
    bool pipe = false;
    bool kv_q8 = false, kv_host = false, pfile = false;
    SamplerParams sp;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "-p") prompt = next();
        else if (a == "-f") {   // the prompt from a file (long contexts: argv caps an argument at 128 KB)
            std::ifstream fp(next(), std::ios::binary);
            if (!fp) { fprintf(stderr, "g9-gen: cannot read the prompt file\n"); return 1; }
            std::stringstream ss; ss << fp.rdbuf(); prompt = ss.str(); pfile = true;
        }
        else if (a == "--kv-host") kv_host = true;   // qwen4exp: K / V in host RAM, a VRAM cache of the selected blocks
        else if (a == "--chat") chat = true;
        else if (a == "--no-think") think = false;
        else if (a == "--show-prompt") show = true;
        else if (a == "-n") n_gen = std::stoi(next());
        else if (a == "--mtp") { const std::string v = next(); mtp_d = v == "auto" ? -2 : std::stoi(v); }   // MTP draft depth 1..4 (greedy)
        else if (a == "--mtp-gap") mtp_gap = std::stof(next());       // adaptive depth (as G9_MTP_GAP)
        else if (a == "--draft-vocab") draft_vocab = std::stoi(next());   // the draft lm_head scores ids 0 .. N - 1 (as G9_MTP_VOCAB)
        else if (a == "--check-n") check_n = true;
        else if (a == "--check-pf") check_pf_ = true;   // decode vs batched prefill logits (KLD), every prompt position
        else if (a == "--depth") depth = std::stoi(next());
        else if (a == "--pp") pp = std::stoi(next());   // bench: prefill of pp random tokens (warm-up + 2 timed runs), then exit
        else if (a == "--kv") kv_q8 = next() == "q8_0";            // KV cache type: f16 (default) or q8_0   // bench: start at KV depth N (zero rows), tg at depth
        else if (a == "--mtp-file") mtp_file = next();       // MTP head from another GGUF; "none": no auto-pickup (mtp_head.h)            // forward_n / commit vs decode(), logits bit for bit
        else if (a == "--dflash") dflash = next();   // Qwen4, greedy: drafts from a DFlash2 GGUF
        else if (a == "--ctx") n_ctx = std::stoi(next());
        else if (a == "--image") image = next();     // with --mmproj: the prompt is a user turn with this image before it
        else if (a == "--mmproj") mmproj = next();
        else if (a == "--batch") batch = std::stoi(next());
        else if (a == "--pipe") pipe = true;   // with --batch: the batched run as two groups in flight (decode_batch_begin / _end)   // test: B prompts in B slots, decode_batch vs each alone (greedy)
        else if (a == "--temp") sp.temp = std::stof(next());
        else if (a == "--top-k") sp.top_k = std::stoi(next());
        else if (a == "--top-p") sp.top_p = std::stof(next());
        else if (a == "--min-p") sp.min_p = std::stof(next());
        else if (a == "--seed") sp.seed = (uint32_t) std::stoul(next());
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }
    Text tx(argv[1]);
    std::vector<int32_t> toks;
    std::string rendered;
    if (chat) toks = tx.chat_tokens({{"user", prompt}}, true, think, &rendered);
    else { toks = tx.tokenize(prompt, true, true); rendered = prompt; }
    if (getenv("G9_PROMPT_MAX")) {   // bench: the first N prompt tokens (long-context runs from a text file)
        const size_t mx = (size_t) std::max(1, atoi(getenv("G9_PROMPT_MAX")));
        if (toks.size() > mx) toks.resize(mx);
    }
    if (show) fprintf(stderr, "--- prompt (%zu tokens) ---\n%s\n---\n", toks.size(), rendered.c_str());
    if (getenv("G9_DUMP_IDS")) {   // the prompt token ids, comma separated (feeds other engines the same prompt)
        for (size_t i = 0; i < toks.size(); ++i) fprintf(stderr, "%s%d", i ? "," : "ids: ", (int) toks[i]);
        fprintf(stderr, "\n");
    }

    GGUFFile f;
    f.open(argv[1]);
    ModelConfig mc = load_config(f);
    if (mc.arch == Arch::INKLING) {   // Inkling 2 Mini: plain decode only (prompt token by token)
        if (mtp_d < 0) mtp_d = 0;
        if (mtp_d || check_n || batch || depth || pp || !image.empty()) {
            fprintf(stderr, "g9-gen: Inkling runs plain decode and --check-pf only (no --mtp, --check-n, --batch, --depth, --pp, --image)\n");
            return 1;
        }
        if ((int) toks.size() + n_gen > n_ctx) { fprintf(stderr, "prompt + n exceeds ctx %d\n", n_ctx); return 1; }
        InkOptions io; io.n_ctx = n_ctx; io.kv_q8 = kv_q8;   // the prompt in chunks of G9_INK_UB (1024) tokens; 1: token by token
        if (getenv("G9_INK_UB")) io.n_ubatch = atoi(getenv("G9_INK_UB"));
        if (check_pf_) io.all_logits = true;
        try {
        Inkling m(f, mc.ink, io);
        if (check_pf_) {
            const int V = m.n_vocab();
            std::vector<std::vector<float>> la;
            std::vector<float> row(V), all((size_t) toks.size() * V);
            for (int32_t t : toks) { m.decode(t); m.logits_to_host(row.data()); la.push_back(row); }
            m.reset();
            for (size_t j0 = 0; j0 < toks.size(); j0 += m.n_ubatch()) {
                const int n = (int) std::min(toks.size() - j0, (size_t) m.n_ubatch());
                m.forward(toks.data() + j0, n, true);
                for (int t = 0; t < n; ++t) m.logits_to_host(all.data() + (j0 + t) * V, t);
            }
            return check_pf(la, all, V);
        }
        print_vram_use("g9-gen");
        Sampler smp(sp, m.n_vocab());
        std::vector<float> lg(m.n_vocab());
        auto t0 = clk::now();
        for (size_t j0 = 0; j0 < toks.size(); j0 += m.n_ubatch()) {
            const int n = (int) std::min(toks.size() - j0, (size_t) m.n_ubatch());
            m.forward(toks.data() + j0, n, false);
        }
        for (int32_t t : toks) smp.accept(t);
        smp.begin_reply();
        m.logits_to_host(lg.data());
        auto t1 = clk::now();
        if (!chat && !pfile) printf("%s", prompt.c_str());
        fflush(stdout);
        int n = 0;
        if (m.chain_ok() && smp.topk_needed() == 1) {
            // greedy chain: the token is the device argmax; decode n + 2 is queued before the host reads token n, so the
            // printing and the graph launch overlap the GPU (the same decodes as below: n_gen of them, the last unused)
            int launched = 0;
            m.argmax_async(0);
            if (launched < n_gen) { m.decode_next(); m.argmax_async(1); ++launched; }
            for (; n < n_gen; ++n) {
                const int32_t t = m.argmax_wait(n & 1);
                if (launched < n_gen) { m.decode_next(); m.argmax_async(n & 1); ++launched; }
                smp.accept(t);
                if (tx.is_eog(t)) break;
                printf("%s", tx.piece(t).c_str());
                if (chat && tx.piece(t, true) == "<|end_message|>") printf("\n\n");
                fflush(stdout);
            }
            G9_CK(hipStreamSynchronize(m.stream()));
            n_gen = 0;   // the loop below is skipped
        }
        for (; n < n_gen; ++n) {
            const int32_t t = smp.sample(lg.data());
            smp.accept(t);
            if (tx.is_eog(t)) break;
            printf("%s", tx.piece(t).c_str());
            if (chat && tx.piece(t, true) == "<|end_message|>") printf("\n\n");   // between the thinking and the answer
            fflush(stdout);
            m.decode(t);
            m.logits_to_host(lg.data());
        }
        auto t2 = clk::now();
        const double tp = std::chrono::duration<double>(t1 - t0).count(), tg = std::chrono::duration<double>(t2 - t1).count();
        fprintf(stderr, "\n\nprefill %zu tokens %.2f s (%.1f tok/s)   decode %d tokens %.2f s (%.1f tok/s)\n", toks.size(), tp,
                toks.size() / tp, n, tg, n / tg);
        } catch (const std::exception & e) { fprintf(stderr, "g9-gen: %s\n", e.what()); return 1; }
        return 0;
    }
    if (mc.arch != Arch::QWEN35) { fprintf(stderr, "g9-gen: unsupported architecture\n"); return 1; }
    if (kv_host) setenv("G9_KV_HOST", "1", 1);   // fit_qwen and the constructor read it
    MtpSettings ms{};
    try {   // the MTP head (built-in, --mtp-file, or a matching mtp-*.gguf next to the model) and its draft settings
        const MtpHead hd = resolve_mtp_head(argv[1], f, mc.qwen, mtp_file);
        const bool batchy = check_n || batch || depth || pp || !image.empty();   // runs that take --mtp literally
        fprintf(stderr, "g9-gen: %s\n", mtp_settings(hd, mc.qwen.has_mtp || !hd.path.empty(), batchy && mtp_d < 0 ? 0 : mtp_d,
                                                      mtp_gap, draft_vocab, true, sp.temp <= 0, ms).c_str());
        mtp_d = ms.depth; mtp_file = mtp_d > 0 ? hd.path : "";
    } catch (const std::exception & e) { fprintf(stderr, "g9-gen: %s\n", e.what()); return 1; }
    try {
        vram_limit_from_env();
        const char * sl = getenv("G9_LAYERS");
        if (sl && *sl) {   // the slice is checked here too, so a bad combination exits cleanly before any GPU work
            if (mc.qwen.qwen4) throw std::runtime_error("G9_LAYERS: Qwen3.8 only (Qwen4 loads whole)");
            for (const char * v : {"G9_SPLIT", "G9_TSPLIT"})
                if (const char * x = getenv(v); x && *x) throw std::runtime_error(std::string("G9_LAYERS and ") + v + " exclude each other");
        }
        if (!sl || !*sl)   // a slice is smaller than the whole model fit_qwen sizes
            fit_qwen_ctx(f, mc.qwen, mtp_d > 0, kv_q8, 0, mtp_file, n_ctx, true, batch > 0 ? batch : 1, argv[1]);
    } catch (const std::exception & e) { fprintf(stderr, "g9-gen: %s\n", e.what()); return 1; }
    QwenOptions o; o.n_ctx = n_ctx; o.load_mtp = mtp_d > 0; o.mtp_path = mtp_file; o.kv_q8 = kv_q8;
    if (batch > 0) o.n_slots = batch;
    o.dflash_path = dflash;
    Qwen35 m(f, mc.qwen, o);
    print_vram_use("g9-gen");
    if (!image.empty()) {   // image + text prompt: vision encoder (mtmd, CPU), our prefill_embd, plain decode
        if (mmproj.empty()) { fprintf(stderr, "g9-gen: --image needs --mmproj\n"); return 1; }
        Vision vis(mmproj, tx);
        std::ifstream fi(image, std::ios::binary);
        if (!fi) { fprintf(stderr, "g9-gen: cannot read %s\n", image.c_str()); return 1; }
        std::stringstream ss; ss << fi.rdbuf();
        const auto p = tx.chat_params({{"user", std::string(vis.marker()) + prompt}}, true, think);
        const auto t0 = clk::now();
        const auto segs = vis.segments(p, {ss.str()}, mc.qwen.n_embd);
        const auto t1 = clk::now();
        const float * lg = nullptr;
        int ntok = 0, nimg = 0;
        for (auto & s : segs) {
            if (s.image) { lg = m.prefill_embd(s.embd.data(), s.nx, s.ny, mtp_d > 0); ntok += s.nx * s.ny; ++nimg;
                           fprintf(stderr, "image: %d x %d = %d rows, position advances %d\n", s.nx, s.ny, s.nx * s.ny, std::max(s.nx, s.ny)); }
            else if (!s.toks.empty()) { lg = m.prefill(s.toks.data(), (int) s.toks.size(), mtp_d > 0); ntok += (int) s.toks.size(); }
        }
        G9_CK(hipStreamSynchronize(m.stream()));
        const auto t2 = clk::now();
        Sampler smp(sp, m.n_vocab());
        std::vector<float> row(m.n_vocab());
        std::string out;
        int n = 0;
        const auto t3 = clk::now();
        for (; n < n_gen; ++n) {
            int32_t t;
            if (sp.temp <= 0) { float v; m.topk_rows(lg, 0, 1, 1, &t, &v); }
            else { m.row_to_host(lg, row.data()); t = smp.sample(row.data()); smp.accept(t); }
            if (tx.is_eog(t)) break;
            const std::string pc = tx.piece(t);
            out += pc; fputs(pc.c_str(), stdout); fflush(stdout);
            lg = m.decode(t);
        }
        const auto t4 = clk::now();
        auto sec = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double>(b - a).count(); };
        fprintf(stderr, "\n\nimage encode %.2f s (%d image%s, CPU)   prefill %d rows %.2f s   decode %d tokens %.2f s (%.1f tok/s)\n",
                vis.encode_ms / 1e3, nimg, nimg == 1 ? "" : "s", ntok, sec(t1, t2), n, sec(t3, t4), n / sec(t3, t4));
        (void) t0;
        return 0;
    }
    if (batch > 0) {   // B prompts (the prompt + " (variant b)"): each decoded alone in slot 0, then all B together
        if (batch > Qwen35::BMAX) { fprintf(stderr, "g9-gen: --batch 1..%d\n", Qwen35::BMAX); return 1; }
        const int B = batch, V = m.n_vocab();
        std::vector<std::vector<int32_t>> P(B), ref(B), got(B);
        std::vector<std::vector<float>> refv(B), gotv(B);   // the top-1 logit of every step: bit for bit
        for (int b = 0; b < B; ++b) P[b] = tx.tokenize(b ? prompt + " (variant " + std::to_string(b) + ")" : prompt, true, true);
        std::vector<int32_t> ids(B); std::vector<float> vals(B);
        auto argmax = [&](const float * lg, int rows) { m.topk_rows(lg, V, rows, 1, ids.data(), vals.data()); };
        double t_alone = 0;
        for (int b = 0; b < B; ++b) {
            m.use_slot(0); m.reset();
            argmax(m.prefill(P[b].data(), (int) P[b].size(), false), 1);
            int32_t y = ids[0];
            auto a = std::chrono::steady_clock::now();
            for (int i = 0; i < n_gen; ++i) { ref[b].push_back(y); argmax(m.decode(y), 1); y = ids[0]; refv[b].push_back(vals[0]); }
            t_alone += std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
        }
        std::vector<int> sl(B); std::vector<int32_t> y(B);
        for (int b = 0; b < B; ++b) {
            sl[b] = b; m.use_slot(b); m.reset();
            argmax(m.prefill(P[b].data(), (int) P[b].size(), false), 1);
            y[b] = ids[0];
        }
        auto a = std::chrono::steady_clock::now();
        if (pipe && B >= 2) {   // group 0: the first (B + 1) / 2 slots, group 1 the rest; each group's next step queued at once
            const int h = (B + 1) / 2, gb[2] = {0, h}, gn[2] = {h, B - h};
            std::vector<int32_t> gi(B); std::vector<float> gv(B);
            for (int g = 0; g < 2; ++g) {
                for (int b = gb[g]; b < gb[g] + gn[g]; ++b) got[b].push_back(y[b]);
                m.decode_batch_begin(g, &sl[gb[g]], &y[gb[g]], gn[g], 1);
            }
            for (int i = 0; i < n_gen; ++i)
                for (int g = 0; g < 2; ++g) {
                    m.decode_batch_end(g, &gi[gb[g]], &gv[gb[g]]);
                    for (int b = gb[g]; b < gb[g] + gn[g]; ++b) { y[b] = gi[b]; gotv[b].push_back(gv[b]); }
                    if (i + 1 < n_gen) {
                        for (int b = gb[g]; b < gb[g] + gn[g]; ++b) got[b].push_back(y[b]);
                        m.decode_batch_begin(g, &sl[gb[g]], &y[gb[g]], gn[g], 1);
                    }
                }
        } else
        for (int i = 0; i < n_gen; ++i) {
            for (int b = 0; b < B; ++b) got[b].push_back(y[b]);
            argmax(m.decode_batch(sl.data(), y.data(), B), B);
            for (int b = 0; b < B; ++b) { y[b] = ids[b]; gotv[b].push_back(vals[b]); }
        }
        const double t_b = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
        int same = 0;
        for (int b = 0; b < B; ++b) {
            int k = 0;
            while (k < n_gen && ref[b][k] == got[b][k]) ++k;
            int kv = 0;
            while (kv < k && !memcmp(&refv[b][kv], &gotv[b][kv], 4)) ++kv;
            same += k == n_gen && kv == n_gen;
            if (k < n_gen) fprintf(stderr, "slot %d: first difference at token %d\n", b, k);
            else if (kv < n_gen) fprintf(stderr, "slot %d: tokens identical, first top-1 logit difference at step %d (%.9g vs %.9g)\n", b, kv, refv[b][kv], gotv[b][kv]);
        }
        fprintf(stderr, "batch %d%s: %d tokens a slot; alone %.1f tok/s, batched %.1f tok/s total (%.1f a slot, %.2fx); %d of %d slots token- and logit-identical\n",
                B, pipe ? " (2 groups in flight)" : "", n_gen, B * n_gen / t_alone, B * n_gen / t_b, n_gen / t_b, t_alone / t_b, same, B);
        // kmap reads the last decode line: here a batched step is one "token" (B tokens, one a slot)
        fprintf(stderr, "decode %d tokens %.2f s (%.2f tok/s) (batched steps of %d slots)\n", n_gen, t_b, n_gen / t_b, B);
        return same == B ? 0 : 2;
    }
    if (pp > 0) {
        std::vector<int32_t> rt(pp);
        uint32_t r = 12345;
        for (auto & t : rt) { r = r * 1664525u + 1013904223u; t = (int32_t) (r % (uint32_t) m.n_vocab()); }
        for (int run = 0; run < 3; ++run) {
            m.reset();
            if (depth > 0) m.bench_depth(depth);
            auto a = std::chrono::steady_clock::now();
            m.prefill(rt.data(), pp, o.load_mtp);
            G9_CK(hipStreamSynchronize(m.stream()));
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
            fprintf(stderr, "pp%d @ depth %d run %d: %.3f s (%.1f tok/s)\n", pp, depth, run, s, pp / s);
        }
        return 0;
    }
    if (depth + (int) toks.size() + n_gen > n_ctx) { fprintf(stderr, "depth + prompt + n exceeds ctx %d\n", n_ctx); return 1; }
    if (depth > 0) m.bench_depth(depth);

    const int V = m.n_vocab(), E = mc.qwen.n_embd, NM = Qwen35::NMAX, NL = getenv("G9_LOOKUP_MAX") ? std::min(NM - 1, atoi(getenv("G9_LOOKUP_MAX"))) : 4;
    if (check_pf_) {
        std::vector<std::vector<float>> la;
        std::vector<float> row(V), all((size_t) toks.size() * V);
        for (int32_t t : toks) { m.decode(t); m.logits_to_host(row.data()); la.push_back(row); }
        m.reset();
        m.prefill(toks.data(), (int) toks.size(), false, all.data());
        if (const char * dp = getenv("G9_PF_DUMP")) {   // debug: [P][V] decode logits then [P][V] prefill logits, fp32
            FILE * fo = fopen(dp, "wb");
            if (fo) { for (auto & r : la) fwrite(r.data(), 4, V, fo); fwrite(all.data(), 4, all.size(), fo); fclose(fo); }
        }
        return check_pf(la, all, V);
    }
    if (check_n) {   // decode() logits of every prompt position vs forward_n chunks of every width 2 .. NMAX with alternating partial commits
        std::vector<std::vector<float>> la;
        std::vector<float> row(V);
        for (int32_t t : toks) { m.decode(t); m.logits_to_host(row.data()); la.push_back(row); }
        m.reset();
        size_t s = 0; int it = 0, bad = 0, cols = 0; double md = 0;
        while (s < toks.size()) {
            const int n = (int) std::min<size_t>(NM - it % (NM - 1), toks.size() - s);   // NMAX, NMAX - 1, .. 2, NMAX, ..
            m.forward_n(&toks[s], n);
            G9_CK(hipStreamSynchronize(m.stream()));
            for (int i = 0; i < n; ++i) {
                m.row_to_host(m.logits_n(i), row.data());
                int nb = 0;
                for (int v = 0; v < V; ++v) if (row[v] != la[s + i][v]) { ++nb; md = std::max(md, (double) std::fabs(row[v] - la[s + i][v])); }
                bad += nb != 0; ++cols;
            }
            const int a = (it++ & 1) ? std::max(1, n / 2) : n;
            m.commit(a);
            s += a;
        }
        printf("check-n: %d of %d columns differ from decode() (max |diff| %.3g) -> %s\n", bad, cols, md, bad ? "FAIL" : "PASS");
        return bad ? 1 : 0;
    }
    if (!dflash.empty()) {   // greedy: a DFlash2 block of drafts a cycle, verified in one forward_n
        if (sp.temp > 0) fprintf(stderr, "g9-gen: --dflash decodes greedy (temp ignored)\n");
        auto ms_of = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        const int P = (int) toks.size(), DP = DflCtl::P;
        const int dv = draft_vocab >= 0 ? draft_vocab : 98304;
        auto t0 = clk::now();
        m.prefill(toks.data(), P, false);
        int32_t y; float yv;
        m.topk_rows(m.logits_n(0), 0, 1, 1, &y, &yv);
        auto t1 = clk::now();
        if (!chat && !pfile) printf("%s", prompt.c_str());
        int n_out = 0; bool done = false;
        auto emit = [&](int32_t t) {
            if (done) return;
            if (tx.is_eog(t) || n_out >= n_gen) { done = true; return; }
            printf("%s", tx.piece(t).c_str()); fflush(stdout); ++n_out;
        };
        emit(y);
        DflCtl ctl;
        int32_t d[8], in[8], ys[8]; float conf[8], vs[8];
        const int s0 = 0;
        double msd = 0, msv = 0;
        while (!done && m.n_past() + NM < n_ctx) {
            const auto a0 = clk::now();
            m.dfl_draft(&s0, &y, 1, d, conf, dv);
            const auto a1 = clk::now();
            const int w = ctl.pick(conf);
            in[0] = y; std::copy(d, d + w, in + 1);
            m.forward_n(in, w + 1);
            m.topk_rows(m.logits_n(0), V, w + 1, 1, ys, vs);
            int a = 0;
            while (a < w && d[a] == ys[a]) ++a;
            m.commit(a + 1);
            const auto a2 = clk::now();
            msd += ms_of(a0, a1); msv += ms_of(a1, a2);
            ctl.time(w + 1, (float) ms_of(a0, a1), (float) ms_of(a1, a2));
            ctl.seen(conf, w, a);
            for (int k = 0; k < a; ++k) emit(d[k]);
            y = ys[a]; emit(y);
        }
        auto t2 = clk::now();
        const double tp = ms_of(t0, t1) / 1e3, tg = ms_of(t1, t2) / 1e3;
        fprintf(stderr, "\n\nprefill %d tokens %.2f s (%.1f tok/s)   decode %d tokens %.2f s (%.1f tok/s)\n", P, tp, P / tp, n_out, tg, n_out / tg);
        const double cy = std::max(1L, ctl.n_cyc);
        fprintf(stderr, "dflash: %ld cycles, %.2f drafts and %.2f accepted a cycle; draft %.2f ms, verify %.2f ms a cycle; confidence scale %.2f\naccepted:", ctl.n_cyc,
                ctl.n_dr / cy, ctl.n_acc / cy, msd / cy, msv / cy, ctl.cal);
        for (int k = 0; k <= DP; ++k) fprintf(stderr, " %ld", ctl.hist[k]);
        fprintf(stderr, "\nby place (tried, held, mean confidence):");
        for (int k = 0; k < DP; ++k) fprintf(stderr, " %ld %.2f %.2f |", ctl.tried[k], ctl.ok[k] / std::max(1.0, (double) ctl.tried[k]), ctl.cs[k] / std::max(1.0, (double) ctl.tried[k]));
        fprintf(stderr, "\nverify ms by columns:");
        for (int k = 1; k <= DP + 1; ++k) fprintf(stderr, " %.1f", ctl.tv[k]);
        fprintf(stderr, "\n");
        return 0;
    }
    Sampler smp(sp, m.n_vocab());
    std::vector<float> lg(m.n_vocab());
    if (mtp_d > 0) {   // greedy MTP: draft mtp_d tokens with the nextn head, verify them in one forward_n
        if (!m.has_mtp()) { fprintf(stderr, "g9-gen: this file has no MTP head\n"); return 1; }
        if (mtp_d > NM - 1) { fprintf(stderr, "g9-gen: --mtp 1..%d\n", NM - 1); return 1; }
        if (sp.temp > 0) fprintf(stderr, "g9-gen: --mtp decodes greedy (temp ignored)\n");
        const hipStream_t st = m.stream();
        auto t0 = clk::now();
        const int P = (int) toks.size();
        int nl = 0;
        const float * lg0 = nullptr;
        if (m.pchunk() > 0 && P > NM && !getenv("G9_PREFILL_N")) lg0 = m.prefill(toks.data(), P, true);   // GEMM prefill (+ MTP pairs)
        for (int s = lg0 ? P : 0; s < P;) {   // prefill: forward_n chunks; MTP pairs (h_{j-1}, x_j) at MTP position j
            const int n = std::min(NM, P - s);
            m.forward_n(&toks[s], n);
            m.commit(n);
            const int HW = m.h_width();   // qwen4exp: the hc-wide residual
            G9_CK(hipMemcpyAsync(m.hcat(), m.hpend(), HW * 4, hipMemcpyDeviceToDevice, st));
            if (n > 1) G9_CK(hipMemcpyAsync(m.hcat() + HW, m.h_n(0), (size_t) (n - 1) * HW * 4, hipMemcpyDeviceToDevice, st));
            G9_CK(hipMemcpyAsync(m.hpend(), m.h_n(n - 1), HW * 4, hipMemcpyDeviceToDevice, st));
            m.mtp(m.hcat(), &toks[s], n, s, false);
            nl = n; s += n;
        }
        int32_t y; float yv;
        m.topk_rows(lg0 ? lg0 : m.logits_n(nl - 1), 0, 1, 1, &y, &yv);
        auto t1 = clk::now();
        if (!chat && !pfile) printf("%s", prompt.c_str());
        fflush(stdout);
        // pending MTP pairs: h rows (device, contiguous) and their tokens; the last pair's logits give draft 0
        const float * ph = m.hpend();
        std::vector<int32_t> pt{y};
        int n_out = 0, cycles = 0, acc_tot = 0;
        std::vector<int> hist(NM, 0);   // accepted drafts a cycle (lookup cycles: up to NM - 1)
        bool done = false;
        auto emit = [&](int32_t t) {
            if (tx.is_eog(t) || n_out >= n_gen) { done = true; return; }
            printf("%s", tx.piece(t).c_str()); fflush(stdout); ++n_out;
        };
        emit(y);
        std::vector<int32_t> d(NM), in(NM), ys(NM), nd(NM); std::vector<float> vs(NM);
        // spec_ctl.h: the depth (1 .. --mtp) from the acceptance so far, and lookup drafts (Qwen4 default; G9_SPEC_ADAPT)
        SpecCtl ctl;
        ctl.init(mtp_d, mc.qwen.qwen4 && ms.spec, ms.vocab);
        ctl.toks(toks.begin(), toks.end()); ctl.tok(y);
        std::vector<int32_t> hs;   // prompt + output, the pending token last (the lookup's history)
        if (ctl.ngk > 0) { hs.assign(toks.begin(), toks.end()); hs.push_back(y); }
        // G9_MTP_PROF=1: GPU time a cycle by phase (events; every phase ends in its top-k's stream sync):
        // draft body, draft lm_head, draft top-k, verify body, verify lm_head, verify top-k, commit + host
        const bool prof = getenv("G9_MTP_PROF") != nullptr;
        m.mtp_vocab = ms.vocab;   // reduced draft vocab (first N ids); --draft-vocab, G9_MTP_VOCAB or the head file
        // gap g (--mtp-gap, G9_MTP_GAP or the head file): adaptive depth - draft k + 1 only while draft k's top-1 logit leads its top-2 by >= g
        const float gap = ms.gap;
        int32_t tk2[2]; float tv2[2]; long dsum = 0;
        auto draft = [&](const float * lg, int k) {   // top-1 into d[k]; true when deeper drafting is warranted
            if (gap <= 0) { m.topk_rows(lg, 0, 1, 1, &d[k], &vs[0], m.mtp_nlog()); return true; }
            m.topk_rows(lg, 0, 1, 2, tk2, tv2, m.mtp_nlog()); d[k] = tk2[0];
            return tv2[0] - tv2[1] >= gap;
        };
        hipEvent_t pe[4] = {}; double pms[7] = {}; bool p3 = false;
        if (prof) { for (auto & e : pe) G9_CK(hipEventCreate(&e)); G9_CK(hipEventCreate(&m.prof_lm)); }
        auto el = [](hipEvent_t a, hipEvent_t b) { float ms; G9_CK(hipEventElapsedTime(&ms, a, b)); return (double) ms; };
        auto pbeg = [&]() { if (prof) { G9_CK(hipEventRecord(pe[0], st)); if (p3) { G9_CK(hipEventSynchronize(pe[0])); pms[6] += el(pe[3], pe[0]); p3 = false; } } };
        auto pmid = [&]() { if (prof) G9_CK(hipEventRecord(pe[1], st)); };
        auto pend = [&](int s) {
            if (!prof) return;
            G9_CK(hipEventRecord(pe[2], st)); G9_CK(hipEventSynchronize(pe[2]));
            pms[s] += el(pe[0], m.prof_lm); pms[s + 1] += el(m.prof_lm, pe[1]); pms[s + 2] += el(pe[1], pe[2]);
            if (s == 3) { G9_CK(hipEventRecord(pe[3], st)); p3 = true; }
        };
        while (!done) {
            if (m.n_past() + mtp_d + 1 > n_ctx) break;
            const int np = (int) pt.size();
            int ng = ctl.lookup([&](int i) { return hs[i]; }, (int) hs.size(), nd.data(), NL);
            if (ng > 0 && m.n_past() + ng + 1 > n_ctx) ng = 0;
            const bool d0 = ng == 0 || ctl.mtp_first();   // the MTP head drafts token 0 (else it only takes the pairs)
            m.mtp_vocab = ctl.draft_vocab();
            pbeg();
            const float * lgd = m.mtp(ph, pt.data(), np, m.n_past() - np + 1, d0);
            pmid();
            bool more = d0 ? draft(lgd, 0) : false;
            pend(0);
            const int32_t md0 = d0 ? d[0] : -1;
            ng = ctl.take(ng, nd.data(), md0);
            if (ng > 0) std::copy(nd.begin(), nd.begin() + ng, d.begin());
            int dd = ng > 0 ? ng : 1;   // drafts this cycle
            for (int k = 1; ng == 0 && k < ctl.mtp_depth() && more; ++k) {
                pbeg();
                lgd = m.mtp(m.mtp_h(), &d[k - 1], 1, m.n_past() + k, true);
                pmid();
                more = draft(lgd, k); ++dd;
                pend(0);
            }
            dsum += dd;
            in[0] = y;
            for (int k = 0; k < dd; ++k) in[k + 1] = d[k];
            pbeg();
            m.forward_n(in.data(), dd + 1);
            pmid();
            m.topk_rows(m.logits_n(0), V, dd + 1, 1, ys.data(), vs.data());
            pend(3);
            int a = 0;
            while (a < dd && d[a] == ys[a]) ++a;
            m.commit(a + 1);
            ctl.seen(md0, md0 >= 0 && md0 == ys[0], ng, a);
            ++cycles; acc_tot += a; ++hist[std::min(a, NM - 1)];
            for (int k = 0; k < a && !done; ++k) emit(d[k]);
            y = ys[a];
            if (!done) emit(y);
            if (ctl.ngk > 0) { for (int k = 0; k < a; ++k) hs.push_back(d[k]); hs.push_back(y); }
            for (int k = 0; k < a; ++k) ctl.tok(d[k]);
            ctl.tok(y);
            ph = m.h_n(0);
            pt.assign(d.begin(), d.begin() + a); pt.push_back(y);
        }
        auto t2 = clk::now();
        const double tp = std::chrono::duration<double>(t1 - t0).count(), tg = std::chrono::duration<double>(t2 - t1).count();
        fprintf(stderr, "\n\nprefill %d tokens %.2f s (%.1f tok/s)   decode %d tokens %.2f s (%.1f tok/s)\n", P, tp, P / tp, n_out, tg, n_out / tg);
        fprintf(stderr, "mtp depth %d: %d cycles, %.2f drafts accepted a cycle (%.1f %%), %.2f tokens a cycle; accepted-count histogram:",
                mtp_d, cycles, (double) acc_tot / std::max(1, cycles), 100.0 * acc_tot / std::max(1, cycles * mtp_d),
                (double) (acc_tot + cycles) / std::max(1, cycles));
        for (int k = 0; k < NM; ++k) fprintf(stderr, " %d", hist[k]);
        fprintf(stderr, "\n");
        if (ctl.adapt || ctl.ngk > 0)
            fprintf(stderr, "spec: depth 2 in %ld of %ld cycles (adapt %d), draft vocab %d in %ld; lookup (k >= %d) %ld cycles, %ld drafts, %ld accepted (%.1f %%)\n",
                    ctl.n_d2, ctl.n_cyc, (int) ctl.adapt, ctl.vfix > 0 ? ctl.vfix : ctl.vcut, ctl.n_vcut, ctl.ngk, ctl.n_ng, ctl.n_ng_dr, ctl.n_ng_acc, 100.0 * ctl.n_ng_acc / std::max(1L, ctl.n_ng_dr));
        if (gap > 0) fprintf(stderr, "adaptive depth (gap %.2f): %.2f drafts a cycle\n", gap, (double) dsum / std::max(1, cycles));
        if (prof) {
            const char * nm[7] = {"draft body", "draft lm_head", "draft top-k", "verify body", "verify lm_head", "verify top-k", "commit + host"};
            double tot = 0;
            for (double v : pms) tot += v;
            fprintf(stderr, "mtp prof, ms a cycle:");
            for (int i = 0; i < 7; ++i) fprintf(stderr, " %s %.2f |", nm[i], pms[i] / std::max(1, cycles));
            fprintf(stderr, " total %.2f (wall %.2f)\n", tot / std::max(1, cycles), tg * 1e3 / std::max(1, cycles));
        }
        return 0;
    }
    auto t0 = clk::now();
    {   // prefill: forward_n chunks (bit-identical to decode(), several columns a matvec), the last token by decode()
        static const bool one = getenv("G9_PREFILL_1") != nullptr;
        const int P = (int) toks.size();
        int s = 0;
        try {
            if (!one && m.pchunk() > 0 && P > NM && !getenv("G9_PREFILL_N")) { m.prefill(toks.data(), P, false); s = P; }   // GEMM prefill
            while (!one && s + 1 < P) { const int n = std::min(NM, P - 1 - s); m.forward_n(&toks[s], n); m.commit(n); s += n; }
        } catch (const std::exception & e) { fprintf(stderr, "g9-gen: chunked prefill off (%s)\n", e.what()); m.reset(); s = 0; }
        for (; s < P; ++s) m.decode(toks[s]);
        for (int32_t t : toks) smp.accept(t);
        smp.begin_reply();
    }
    const int K = smp.topk_needed();
    std::vector<int32_t> tki(64); std::vector<float> tkv(64);
    auto next = [&]() { if (K) m.topk_to_host(K, tki.data(), tkv.data()); else m.logits_to_host(lg.data()); };
    next();
    auto t1 = clk::now();
    if (!chat && !pfile) printf("%s", prompt.c_str());
    fflush(stdout);
    int n = 0;
    for (; n < n_gen; ++n) {
        const int32_t t = K ? smp.sample_topk(tki.data(), tkv.data(), K) : smp.sample(lg.data());
        smp.accept(t);
        if (tx.is_eog(t)) break;
        printf("%s", tx.piece(t).c_str());
        fflush(stdout);
        m.decode(t);
        next();
    }
    auto t2 = clk::now();
    const double tp = std::chrono::duration<double>(t1 - t0).count(), tg = std::chrono::duration<double>(t2 - t1).count();
    fprintf(stderr, "\n\nprefill %zu tokens %.2f s (%.1f tok/s)   decode %d tokens %.2f s (%.1f tok/s)\n", toks.size(), tp,
            toks.size() / tp, n, tg, n / tg);
    return 0;
}
