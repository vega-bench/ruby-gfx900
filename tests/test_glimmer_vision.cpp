// Muse Glimmer 1.5 vision encoder test (src/text/glimmer_vision.cpp), CPU only.
//
//   g++ -O3 -fopenmp -march=native -std=c++17 -Isrc/text src/text/glimmer_vision.cpp tests/test_glimmer_vision.cpp -o test_glimmer_vision
//   ./test_glimmer_vision /path/mmproj-Muse-Glimmer-1.5-30B-BF16.gguf [--size WxH] [--threads N] [--dump out.f32] [--ref ref.f32]
//
// --gpu DEV[,DEV1]: also the tower on that card against this CPU encode (images and a video pair): the CMake target test_glimmer_vision_gpu
//   (this file with g9core, G9_VISION_GPU_TEST); test_glimmer_vision has no GPU code and says so.
//   With DEV1 the larger pictures run on both cards; G9_VISION_DUAL=0 leaves it out, for a comparison with the same command line.
//   --cache DIR keeps the CPU's rows there (minutes an image on a small machine), a file for each set of options that changes them;
//   --fill only makes them, without the card.
//
// Checks: the GGUF binds completely (every tensor used, none missing), the preprocessing sizes match mtmd's
// muse_glimmer_grid_size, a synthetic image encodes to [n, 6656] finite rows, twice bit-identically. --dump
// writes the rows (raw f32) and the synthetic RGB (<out>.rgb) for a parity run against llama.cpp mtmd; --ref
// compares against such a reference dump (cosine per row, max abs diff).
#include "glimmer_vision.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, ...)                                       \
    do {                                                       \
        if (cond) {                                            \
            printf("  ok    " __VA_ARGS__);                    \
        } else {                                               \
            printf("  FAIL  " __VA_ARGS__);                    \
            ++g_fail;                                          \
        }                                                      \
        printf("\n");                                          \
    } while (0)

static std::vector<uint8_t> synthetic_rgb(int w, int h) {
    std::vector<uint8_t> img((size_t) w * h * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            uint8_t * p = &img[((size_t) y * w + x) * 3];
            const double cx = x - w / 2.0, cy = y - h / 2.0;
            p[0] = (uint8_t) (255.0 * x / (w - 1));                                       // red: horizontal ramp
            p[1] = (uint8_t) (255.0 * y / (h - 1));                                       // green: vertical ramp
            p[2] = (uint8_t) (127.5 + 127.5 * std::sin(std::sqrt(cx * cx + cy * cy) / 6.0)); // blue: rings
            if ((x / 32 + y / 32) % 2 == 0 && x > w / 4 && x < 3 * w / 4 && y > h / 4 && y < 3 * h / 4)
                p[0] = p[1] = p[2] = 255;                                                 // a white checker
        }
    return img;
}

// between steps: wait while a card is warm (G9_TEST_COOL: HBM / junction C to stop at, default 66; back on 12 below), so that a long gate
// stays inside a bench machine's limits
static void cool() {
    static const int lim = getenv("G9_TEST_COOL") ? atoi(getenv("G9_TEST_COOL")) : 66;
    auto hottest = [] {
        int m = 0;
        for (int c = 0; c < 8; ++c)
            for (int h = 0; h < 16; ++h)
                for (int t = 2; t <= 3; ++t) {
                    const std::string p = "/sys/class/drm/card" + std::to_string(c) + "/device/hwmon/hwmon" + std::to_string(h) + "/temp" + std::to_string(t) + "_input";
                    if (FILE * f = fopen(p.c_str(), "r")) { int v = 0; if (fscanf(f, "%d", &v) == 1) m = std::max(m, v / 1000); fclose(f); }
                }
        return m;
    };
    if (lim <= 0 || hottest() < lim) return;
    for (int i = 0; i < 600 && hottest() >= lim - 12; ++i) std::this_thread::sleep_for(std::chrono::seconds(1));
}

// rows of b against a: the average cosine, the smallest, rows below 0.99
static void cosines(const g9::GlimmerVisionOutput & a, const g9::GlimmerVisionOutput & b, double & avg, double & mn, int & below, double & rel) {
    avg = 0; mn = 1; below = 0;
    double dn = 0, rn = 0;
    for (int t = 0; t < a.n_tokens; ++t) {
        double ab = 0, aa = 0, bb = 0;
        for (int e = 0; e < a.n_embd; ++e) {
            const double x = a.embd[(size_t) t * a.n_embd + e], y = b.embd[(size_t) t * a.n_embd + e];
            ab += x * y; aa += x * x; bb += y * y; dn += (x - y) * (x - y);
        }
        const double c = ab / std::sqrt(aa * bb + 1e-30);
        avg += c / a.n_tokens; mn = std::min(mn, c); below += c < 0.99; rn += aa;
    }
    rel = std::sqrt(dn / rn);
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s mmproj.gguf [--size WxH] [--threads N] [--dump out.f32] [--ref ref.f32] [--dump-dir dir] [--fp32-acts] [--fp32-patch] [--max-tokens N]\n", argv[0]);
        return 2;
    }
    const std::string path = argv[1];
    int W = 256, H = 256;
    g9::GlimmerVisionEncoder::Options opt;
    opt.verbose = true;
    std::string dump, ref;
    int gpu = -1, gpu1 = -1;
    bool fill = false, layers = false;
    std::string cache, only;   // --only: one of the images below by name (image-896x896): a card cools between runs
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--size" && i + 1 < argc) sscanf(argv[++i], "%dx%d", &W, &H);
        else if (a == "--threads" && i + 1 < argc) opt.n_threads = atoi(argv[++i]);
        else if (a == "--dump" && i + 1 < argc) dump = argv[++i];
        else if (a == "--ref" && i + 1 < argc) ref = argv[++i];
        else if (a == "--gpu" && i + 1 < argc) sscanf(argv[++i], "%d,%d", &gpu, &gpu1);
        else if (a == "--cache" && i + 1 < argc) cache = argv[++i];
        else if (a == "--fill") fill = true;
        else if (a == "--layers") layers = true;
        else if (a == "--only" && i + 1 < argc) only = argv[++i];
        else if (a == "--fp32-acts") opt.bf16_activations = false;
        else if (a == "--fp32-patch") opt.f16_patch_embd = false;
        else if (a == "--max-tokens" && i + 1 < argc) opt.max_tokens = atoi(argv[++i]);
        else if (a == "--dump-dir" && i + 1 < argc) {
            // intermediates as <dir>/<name>.f32, for a parity diff against mtmd's cb_eval tensors (first encode only)
            const std::string dir = argv[++i];
            auto done = std::make_shared<bool>(false);
            opt.debug = [dir, done](const char * name, const float * d, int rows, int cols) {
                if (*done) return;
                std::ofstream(dir + "/" + name + ".f32", std::ios::binary).write((const char *) d, (size_t) rows * cols * sizeof(float));
                if (std::string(name) == "projected") *done = true;
            };
        }
    }

    printf("[probe]\n");
    const std::string ptype = g9::GlimmerVisionEncoder::probe_projector_type(path);
    CHECK(ptype == "muse-glimmer-1.5", "projector type '%s'", ptype.c_str());

    printf("[preprocess sizes]\n");
    {
        struct Case { int w, h, max_tok, patch_hw, ew, eh; };
        const Case cases[] = {
            {256, 256, 1024, 28, 280, 280},      // 9.14 patches a side: 9 and 10 tie on aspect, the larger wins
            {896, 896, 1024, 28, 896, 896},
            {1920, 1080, 1024, 28, 1176, 672},   // 42x24 = 1008 <= 1024
            {100, 3000, 1024, 28, 112, 3024},    // 4x108 = 432 tokens: the aspect ratio picks the rounding
            {640, 480, 256, 56, 672, 504},       // video frame: 12x9, exact 4:3
        };
        for (const Case & c : cases) {
            int ow, oh;
            g9::GlimmerVisionEncoder::grid_size(c.w, c.h, c.patch_hw, c.max_tok, ow, oh);
            const int toks = (ow / c.patch_hw) * (oh / c.patch_hw);
            CHECK(ow == c.ew && oh == c.eh && toks <= c.max_tok, "%dx%d (cap %d, %d px) -> %dx%d (%d tokens)",
                  c.w, c.h, c.max_tok, c.patch_hw, ow, oh, toks);
        }
        // a flat image stays flat through the Lanczos resize
        std::vector<uint8_t> flat((size_t) 300 * 200 * 3, 77);
        const auto r = g9::GlimmerVisionEncoder::resize_lanczos(flat.data(), 300, 200, 280, 252);
        bool same = r.size() == (size_t) 280 * 252 * 3;
        for (uint8_t v : r) same = same && v == 77;
        CHECK(same, "Lanczos keeps a flat 300x200 image flat at 280x252");
    }

    printf("[two cards: whole windows to each]\n");
    {
        using Segs = std::vector<std::pair<int, int>>;
        const auto segs = [](int gw, int gh) {   // the encoder's windows of a gw x gh patch grid: offset, length
            Segs s;
            int o = 0;
            for (int y = 0; y < gh; y += 32) for (int x = 0; x < gw; x += 32) { const int n = std::min(32, gw - x) * std::min(32, gh - y); s.push_back({o, n}); o += n; }
            return s;
        };
        struct Case { int gw, gh, s, t0; };   // patches; the second card's first window, the home card's patches
        const Case cases[] = {
            {20, 20, 0, 0},         // one window
            {40, 20, 0, 0},         // two, but 800 patches
            {64, 64, 2, 2048},      // 896x896
            {84, 48, 2, 2048},      // 1280x720: 2048 + 1984
            {48, 36, 1, 1024},      // a video pair of 640x480: 1024, 512, 128, 64
            {48, 84, 3, 2560},      // 720x1280: 1536 + 2496 would be more than the second card has buffers for
        };
        for (const Case & c : cases) {
            const Segs sg = segs(c.gw, c.gh);
            const int s = g9::glimmer_vision_split(sg, 2048), t0 = s ? sg[s].first : 0;
            CHECK(s == c.s && t0 == c.t0, "%dx%d patches, %zu windows: %d + %d patches", c.gw, c.gh, sg.size(), s ? t0 : c.gw * c.gh, s ? c.gw * c.gh - t0 : 0);
        }
    }

    printf("[load]\n");
    const auto t0 = std::chrono::steady_clock::now();
    g9::GlimmerVisionEncoder enc(path, opt);
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const auto & hp = enc.hparams();
    printf("  %s: %d layers, d=%d ff=%d heads=%d patch=%d merge=%d pos_grid=%d proj=%d eps=%g mean=%.2f std=%.2f\n",
           hp.projector_type.c_str(), hp.n_layer, hp.n_embd, hp.n_ff, hp.n_head, hp.patch_size, hp.n_merge,
           hp.pos_grid, hp.proj_dim, hp.eps, hp.mean[0], hp.std[0]);
    CHECK(enc.n_tensors_file() == 810 && enc.n_tensors_bound() == enc.n_tensors_file(),
          "tensors bound %zu / in file %zu (0 missing, 0 unmatched), %.2f GiB mapped, load %.0f ms",
          enc.n_tensors_bound(), enc.n_tensors_file(), enc.weight_bytes() / 1073741824.0, load_ms);
    CHECK(hp.n_layer == 50 && hp.n_embd == 1536 && hp.n_ff == 8960 && hp.n_head == 16 && hp.patch_size == 14 &&
          hp.n_merge == 2 && hp.proj_dim == 6656 && hp.pos_grid == 32, "ViT-G/14 hparams as expected");

    if (gpu >= 0 || fill) {
        printf("[card %d against the CPU encode]\n", gpu);
        // --layers: the residual stream after every layer, the card's against the CPU's (the first image, encoded twice)
        std::map<std::string, std::vector<float>> lay[2];
        int side = 0;
        if (layers) opt.debug = [&](const char * n, const float * d, int r, int c) {
            if (!lay[side].count(n)) lay[side][n].assign(d, d + (size_t) r * c);
        };
        g9::GlimmerVisionEncoder ge(path, opt);
        std::string info;
#ifdef G9_VISION_GPU_TEST   // this reference also brings g9core's glimmer.o in: glimmer_vision_gpu_make alone is a weak one
        printf("  the fit check keeps %.0f MB free for it\n", g9::glimmer_vision_gpu_need_bytes(path, opt.max_tokens) / 1048576.0);
#endif
        if (!fill) {
            const auto tg = std::chrono::steady_clock::now();
            const bool on = gpu1 >= 0 ? ge.enable_gpu(gpu, gpu1, info) : ge.enable_gpu(gpu, info);
            printf("  %s, set up in %.0f ms\n", info.c_str(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg).count());
            CHECK(on, "the encoder is on the card");
            if (!on) return 1;
            const char * du = getenv("G9_VISION_DUAL");   // not one card's times for two's
            if (gpu1 >= 0) CHECK((info.rfind("cards ", 0) == 0) == !(du && *du && atoi(du) == 0), "%s", gpu1 == gpu ? "two different cards" : "the second card is in use, or off by G9_VISION_DUAL=0");
        }
        auto cmp = [&](int w, int h, bool video) {
            const std::string name = std::string(video ? "video" : "image") + "-" + std::to_string(w) + "x" + std::to_string(h);
            if (!only.empty() && name != only) return;
            const auto rgb = synthetic_rgb(w, h);
            auto run = [&](const g9::GlimmerVisionEncoder & e) { return video ? e.encode_video_pair(rgb.data(), rgb.data(), w, h) : e.encode_rgb(rgb.data(), w, h); };
            g9::GlimmerVisionOutput c;
            // what the rows depend on is in the name (the options left at their defaults: as before)
            const std::string file = cache + "/" + name + (opt.bf16_activations ? "" : "-fp32-acts") + (opt.f16_patch_embd ? "" : "-fp32-patch") +
                                     (opt.max_tokens == 1024 ? "" : "-max" + std::to_string(opt.max_tokens)) + ".f32";
            std::ifstream f;
            if (!cache.empty()) f.open(file, std::ios::binary);
            if (f) {
                c.n_embd = enc.n_embd_out();
                c.n_tokens = enc.n_output_tokens(w, h, video);
                c.embd.resize((size_t) c.n_tokens * c.n_embd);
                f.read((char *) &c.encode_ms, sizeof(double));
                f.read((char *) c.embd.data(), c.embd.size() * 4);
                CHECK((bool) f, "%s: the CPU's rows from %s", name.c_str(), file.c_str());
            } else if (!cache.empty() && !fill) {
                printf("  %s: no CPU rows in %s (--fill), skipped\n", name.c_str(), cache.c_str());
                return;
            } else {
                c = run(enc);
                if (!cache.empty()) {
                    std::ofstream o(file, std::ios::binary);
                    o.write((const char *) &c.encode_ms, sizeof(double));
                    o.write((const char *) c.embd.data(), c.embd.size() * 4);
                }
            }
            if (fill) { printf("  %s: CPU %.0f ms\n", name.c_str(), c.encode_ms); return; }
            cool(); const auto g0 = run(ge);
            cool(); const auto g1 = run(ge);
            cool(); const auto g2 = run(ge);
            double avg = 0, mn = 0, rel = 0;
            int below = 0;
            CHECK(g0.gpu && g1.gpu && g1.n_tokens == c.n_tokens, "%s: encoded on the card, %d rows", name.c_str(), g1.n_tokens);
            if (g1.n_tokens != c.n_tokens) return;
            cosines(c, g1, avg, mn, below, rel);
            printf("  %s: CPU %.0f ms, card %.0f / %.0f / %.0f ms (first / then); cosine avg %.6f min %.6f, rows < 0.99: %d of %d, rel L2 %.4g\n",
                   name.c_str(), c.encode_ms, g0.encode_ms, g1.encode_ms, g2.encode_ms, avg, mn, below, c.n_tokens, rel);
            CHECK(avg >= 0.999, "%s: average cosine %.6f >= 0.999", name.c_str(), avg);
            CHECK(g0.embd == g1.embd && g1.embd == g2.embd, "%s: the same bits every time", name.c_str());
        };
        if (layers && !fill) {
            const auto rgb = synthetic_rgb(W, H);
            side = 1; (void) ge.encode_rgb(rgb.data(), W, H);
            side = 0; { g9::GlimmerVisionEncoder ce(path, opt); (void) ce.encode_rgb(rgb.data(), W, H); }
            std::vector<std::string> names = {"layer_inp_normed-0", "attn_out-0", "ffn_out-0"};
            for (int il = 0; il < hp.n_layer; ++il) names.push_back("layer_out-" + std::to_string(il));
            for (auto & nm : names) {
                const auto a = lay[0].find(nm), b = lay[1].find(nm);
                if (a == lay[0].end() || b == lay[1].end()) continue;
                double dn = 0, rn = 0, mx = 0, md = 0;
                for (size_t i = 0; i < a->second.size(); ++i) {
                    const double x = a->second[i], d = x - b->second[i];
                    dn += d * d; rn += x * x; mx = std::max(mx, std::fabs(x)); md = std::max(md, std::fabs(d));
                }
                printf("  %-18s rel L2 %.3g, max |x| %.4g, max |diff| %.3g\n", nm.c_str(), std::sqrt(dn / rn), mx, md);
            }
            return 0;
        }
        cmp(W, H, false);
        cmp(896, 896, false);
        cmp(1280, 720, false);
        cmp(640, 480, true);
        printf("%s (%d failures)\n", g_fail ? "FAILED" : "PASSED", g_fail);
        return g_fail ? 1 : 0;
    }

    printf("[encode %dx%d synthetic RGB, CPU]\n", W, H);
    const auto img = synthetic_rgb(W, H);
    const int expect_n = enc.n_output_tokens(W, H);
    auto out = enc.encode_rgb(img.data(), W, H);
    size_t n_bad = 0;
    double sum = 0, sum2 = 0;
    float mn = INFINITY, mx = -INFINITY;
    for (float v : out.embd) {
        if (!std::isfinite(v)) { ++n_bad; continue; }
        sum += v; sum2 += (double) v * v;
        mn = std::min(mn, v); mx = std::max(mx, v);
    }
    const double mean = sum / out.embd.size(), sd = std::sqrt(std::max(0.0, sum2 / out.embd.size() - mean * mean));
    printf("  input %dx%d -> resized %dx%d -> grid %dx%d\n", W, H, out.in_w, out.in_h, out.nx, out.ny);
    CHECK(out.n_tokens == expect_n && out.n_embd == 6656 && out.embd.size() == (size_t) out.n_tokens * out.n_embd,
          "shape [%d, %d] (expected [%d, 6656])", out.n_tokens, out.n_embd, expect_n);
    CHECK(n_bad == 0, "all %zu values finite (%zu NaN/Inf)", out.embd.size(), n_bad);
    printf("  stats: mean %.5f  std %.5f  min %.4f  max %.4f\n", mean, sd, mn, mx);
    printf("  row 0 [0:6]: %.5f %.5f %.5f %.5f %.5f %.5f\n", out.embd[0], out.embd[1], out.embd[2], out.embd[3], out.embd[4], out.embd[5]);
    CHECK(sd > 1e-3, "rows are not constant (std %.4g)", sd);
    // different rows for different image content
    {
        double d = 0;
        const size_t last = (size_t) (out.n_tokens - 1) * out.n_embd;
        for (int e = 0; e < out.n_embd; ++e) d += std::fabs(out.embd[e] - out.embd[last + e]);
        CHECK(d > 0, "first and last rows differ (L1 %.3f)", d);
    }
    printf("  elapsed: preprocess %.1f ms, encode %.0f ms (cold page cache possible)\n", out.preprocess_ms, out.encode_ms);

    auto out2 = enc.encode_rgb(img.data(), W, H);
    const bool same = out2.embd == out.embd;
    CHECK(same, "second encode bit-identical (warm: encode %.0f ms)", out2.encode_ms);

    if (!dump.empty()) {
        std::ofstream(dump, std::ios::binary).write((const char *) out.embd.data(), out.embd.size() * sizeof(float));
        std::ofstream(dump + ".rgb", std::ios::binary).write((const char *) img.data(), img.size());
        printf("  dumped %s (%d x %d f32) and %s.rgb (%dx%d RGB)\n", dump.c_str(), out.n_tokens, out.n_embd, dump.c_str(), W, H);
    }
    if (!ref.empty()) {
        std::ifstream f(ref, std::ios::binary | std::ios::ate);
        const size_t n = f ? (size_t) f.tellg() / sizeof(float) : 0;
        CHECK(n == out.embd.size(), "reference %s has %zu floats (expected %zu)", ref.c_str(), n, out.embd.size());
        if (n == out.embd.size()) {
            std::vector<float> r(n);
            f.seekg(0);
            f.read((char *) r.data(), n * sizeof(float));
            // The reference disagrees with itself: mtmd CPU flash-attn on vs off (F16 vs F32 K/V) gives avg cosine
            // 0.99941, 9/1008 rows < 0.99, 2 < 0.95 on 1280x720, because a few tokens carry massive activations
            // (|x| ~2e5 in layer 49) that amplify rounding. So judge the average and the share of outlier rows.
            double cmin = 1, cavg = 0, maxd = 0, rn = 0, dn = 0;
            int below = 0;
            for (int t = 0; t < out.n_tokens; ++t) {
                double ab = 0, aa = 0, bb = 0;
                for (int e = 0; e < out.n_embd; ++e) {
                    const double a = out.embd[(size_t) t * out.n_embd + e], b = r[(size_t) t * out.n_embd + e];
                    ab += a * b; aa += a * a; bb += b * b;
                    maxd = std::max(maxd, std::fabs(a - b));
                    dn += (a - b) * (a - b); rn += b * b;
                }
                const double c = ab / std::sqrt(aa * bb + 1e-30);
                cmin = std::min(cmin, c);
                cavg += c / out.n_tokens;
                below += c < 0.99;
            }
            printf("  vs reference: cosine avg %.6f min %.6f, rows < 0.99: %d/%d, max |diff| %.4g, rel L2 %.4g\n",
                   cavg, cmin, below, out.n_tokens, maxd, std::sqrt(dn / rn));
            CHECK(cavg > 0.999 && below <= out.n_tokens / 50 + 1, "parity: avg cosine > 0.999 and <= 2%% of rows below 0.99");
        }
    }

    printf("%s (%d failures)\n", g_fail ? "FAILED" : "PASSED", g_fail);
    return g_fail ? 1 : 0;
}
