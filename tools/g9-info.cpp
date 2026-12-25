// g9-info MODEL.gguf [--keys] [--tensors] [--layouts] [--fit [GB[,GB..]|gpu]] [--mtp-file F|none] [--dflash-file F] [--mmproj F] [--slots N]:
// config from metadata, type histogram, kernel coverage.
// --fit [GB]: the VRAM fit check's figures on the CPU (weights, buffers, KV a token, MTP head as the engine would load it)
//   and the most context that fits in GB free a card, as g9-server (default 16 GiB less 0.2 GB, as ruby pull: an
//   estimate of a 16 GB card's free memory). GB,GB: the free memory of card 0, card 1, ..; gpu: read from the cards, which
//   gives the server's own number. It is the server's check itself (fit_qwen_cards / fit_glimmer_cards), so it follows the same
//   environment: G9_RSPLIT, G9_TSPLIT, G9_SPLIT (a line a card; the card with the least room decides), G9_KV_HOST, G9_CKPT_VRAM, ..
// --mtp-file, --dflash-file, --slots: as g9-server's (only --fit reads them). --mmproj (Muse Glimmer): room for the vision tower on
//   the home card too, as g9-server keeps it (G9_VISION_GPU; G9_GL_IMAGE_MAX_TOKENS, G9_VISION_SPARE_MB, G9_VISION_RESIDENT).
// --layouts: one tab-separated line per matrix the engine uploads, with the layout it picks (input for kernel tuning):
//   M name type_id type K N n_mat used visits role layout ktype glu
// type_id / type: the GGUF type; K: row length; N: rows a matrix; n_mat: matrices (experts) in the tensor;
// used: matrices a decoded token multiplies (n_expert_used for an expert stack, else 1); visits: times a decoded token
// runs the block (Inkling's loop core: loop_count); role: trunk | head | mtp (nextn blocks: loaded with MTP only);
// layout: row | r4 (ROW + R4 repack) | v4 | raw (raw rows, not a matvec: the fused GDN alpha / beta) | none;
// ktype: the kernel's type id (R4: ruby pseudo types); glu: 1 on ffn_gate / ffn_up when single-token decode runs
// the pair as one fused gate + up + SWIGLU kernel (mv_q8_glu), else 0. G9_LAYOUT / G9_R4 / G9_NO_FUSE apply as in
// the engine; a tune table (G9_TUNE) is not loaded, so tuned kernel choices are not shown. One card, no split.
// No GPU needed (but for --fit gpu).
#include "gguf_file.h"
#include "config.h"
#include "repack.h"
#include "model.h"
#include "mv.h"
#include "qwen35.h"
#include "inkling.h"
#include "glimmer.h"
#include "nemochonk.h"
#include "fit.h"
#include "mtp_head.h"
#include "../src/models/qwen4-35b-a3b/dflash2.h"
#include "../src/models/muse-glimmer/dflash2.h"
#include "../src/text/glimmer_vision.h"
#include <sys/stat.h>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <map>
#include <string>
#include <vector>
#include <stdexcept>

using namespace g9;

static int block_of(const std::string & n) {   // blk.<i>. -> i, else -1
    if (n.rfind("blk.", 0) != 0) return -1;
    return atoi(n.c_str() + 4);
}

// is_mat of the engine that runs mc (Weights::load)
static bool engine_mat(const ModelConfig & mc, const TensorInfo & t) {
    if (mc.arch == Arch::QWEN35) return qwen35_is_mat(t, mc.qwen.qwen4);
    if (mc.arch == Arch::GLIMMER) return glimmer_is_mat(t);
    if (mc.arch == Arch::NEMOCHONK) return nemochonk_is_mat(t);
    return inkling_is_mat(t);
}

static void layouts(const GGUFFile & f, const ModelConfig & mc) {
    const bool qwen = mc.arch == Arch::QWEN35 || mc.arch == Arch::GLIMMER;   // Glimmer: dense, one visit a block
    std::map<int, int> visits;   // block -> evaluations a token
    if (!qwen) for (int b : mc.ink.eval_block()) visits[b]++;
    const bool tied = f.find("output.weight") == nullptr;
    const int used = qwen ? (mc.qwen.moe ? mc.qwen.n_expert_used : 1) : mc.ink.n_expert_used;
    printf("# arch %s tied %d n_expert_used %d\n", mc.arch == Arch::GLIMMER ? "muse-glimmer" : qwen ? (mc.qwen.qwen4 ? "qwen4" : "qwen35") : "inkling",
           tied ? 1 : 0, used);
    std::map<std::string, V4Layout> L;
    std::vector<const TensorInfo *> mats;
    for (auto & t : f.tensors()) {
        if (!engine_mat(mc, t)) continue;
        if (t.name == "token_embd.weight" && (!qwen || !tied)) continue;   // looked up on the host, not a matvec
        if (t.name == "per_layer_token_embd.weight") continue;            // Qwen4 n-gram table: host mmap, not a matvec
        mats.push_back(&t);
        try { L[t.name] = weight_layout(t); } catch (std::exception &) {}
    }
    for (const TensorInfo * tp : mats) {
        const TensorInfo & t = *tp;
        const int b = block_of(t.name);
        const char * role = b < 0 ? "head" : mc.arch == Arch::QWEN35 && b >= mc.qwen.n_layer ? "mtp" : "trunk";
        const int64_t n_mat = t.ne[2] * t.ne[3];
        const int vis = b < 0 || qwen ? 1 : visits.count(b) ? visits[b] : 0;
        const char * lay = "none";
        int kt = (int) t.type, glu = 0;
        auto it = L.find(t.name);
        if (it != L.end()) {
            const V4Layout & l = it->second;
            lay = !l.row ? "v4" : l.r4 ? "r4" : row_possible(l.type, t.ne[0], n_mat) ? "row" : "raw";
            kt = row_kernel_type(l);
            if (qwen && b >= 0) {
                const bool up = t.name.find("ffn_up.weight") != std::string::npos, gate = t.name.find("ffn_gate.weight") != std::string::npos;
                if (up || gate) {
                    const std::string pre = t.name.substr(0, t.name.rfind(up ? "ffn_up" : "ffn_gate"));
                    auto u = L.find(pre + "ffn_up.weight"), g = L.find(pre + "ffn_gate.weight");
                    if (u != L.end() && g != L.end()) glu = mv_q8_glu_ok(DevMat{u->second, nullptr}, DevMat{g->second, nullptr}) ? 1 : 0;
                }
            }
        }
        printf("M\t%s\t%d\t%s\t%lld\t%lld\t%lld\t%d\t%d\t%s\t%s\t%d\t%d\n", t.name.c_str(), (int) t.type, type_name(t.type),
               (long long) t.ne[0], (long long) t.ne[1], (long long) n_mat, n_mat > 1 ? used : 1, vis, role, lay, kt, glu);
    }
}

// ---- --fit
struct FitArgs {
    std::vector<double> gb = {16.0 * 1.073741824 - 0.2};   // free a card (the last one for every further card): as ruby pull, the card less 0.2 GB
    bool gpu = false;                                       // read from the cards
    std::string mtp_file, dflash, mmproj;
    int slots = 1;

    int n_dev() const {
        int n = 0;
        if (gpu) { if (hipGetDeviceCount(&n) != hipSuccess || n < 1) throw std::runtime_error("--fit gpu: no card"); }
        return n;
    }
    FitRoom room() const {
        if (gpu) return fit_room_gpu;
        return [this](int dev, FitPlan & p) { p.free = p.total = (size_t) (gb[std::min((size_t) std::max(dev, 0), gb.size() - 1)] * 1e9); };
    }
    std::string what() const {
        if (gpu) return "the cards' free memory";
        std::string s;
        char b[32];
        for (double g : gb) { snprintf(b, sizeof b, "%s%.2f", s.empty() ? "" : " / ", g); s += b; }
        return s + " GB free a card";
    }
    size_t dflash_size() const {
        struct stat sd;
        if (stat(dflash.c_str(), &sd) != 0) throw std::runtime_error("cannot read " + dflash);
        return (size_t) sd.st_size;
    }
};

// "f16  KV, MTP on : .."; two cards: the most that fits, then a line a card
static void fit_line(const char * what, const FitCards & fc, int slots, int cap) {
    const int mx = std::min(fc.max_ctx(slots), cap);
    auto figures = [&](const FitPlan & p) {
        printf("weights %.2f GB + buffers %.2f GB + KV %.1f KiB a token", p.weights / 1e9, (p.fixed + (size_t) slots * p.per_slot) / 1e9,
               (p.per_token * slots + p.per_token_all) / 1024.0);
    };
    if (fc.c.size() == 1) {
        printf("    %s: ", what); figures(fc.c[0].p); printf(": most that fits --ctx %d\n", mx);
        return;
    }
    printf("    %s: most that fits --ctx %d (card %d decides)", what, mx, fc.c[fc.tight(slots)].dev);
    if (fc.split_k) printf(", K = %d%s: layers 0 .. %d on card %d", fc.split_k, fc.k_chosen ? " chosen" : "", fc.split_k - 1, fc.c[0].dev);
    printf("\n");
    for (const FitCard & x : fc.c) {
        printf("      card %d (%s): ", x.dev, x.role); figures(x.p);
        printf(" = %.2f of %.2f GB free at --ctx %d; alone --ctx %d\n", x.p.need(mx, slots) / 1e9, x.p.free / 1e9, mx, std::min(x.p.max_ctx(slots), cap));
    }
}

static std::string split_env() {
    std::string s;
    for (const char * v : {"G9_RSPLIT", "G9_TSPLIT", "G9_SPLIT", "G9_KV_HOST"})
        if (const char * e = getenv(v); e && *e) s += std::string(", ") + v + "=" + e;
    return s;
}

// f16 and q8_0 KV, MTP as the engine would pick it and off
static void fit_report(const char * path, const GGUFFile & f, const QwenConfig & c, const FitArgs & a) {
    const MtpHead hd = resolve_mtp_head(path, f, c, a.mtp_file);
    const bool mtp = c.has_mtp || !hd.path.empty();
    const char * kh = getenv("G9_KV_HOST");
    if (c.qwen4 && a.slots > 1 && kh && atoi(kh)) setenv("G9_KV_SLOTS", "4096", 0);   // as g9-server: a smaller block cache a slot
    fit_extra = a.dflash.empty() ? 0 : DFlash2::vram_bytes(a.dflash_size(), a.slots);
    // g9-server: ckpt_vram_per_slot(slots) checkpoints in VRAM (one slot: 4; G9_CKPT_VRAM), none under a split (fit_ckpt_vram)
    const int ck = fit_ckpt_vram(a.slots);
    printf("  fit (estimate: the engine's own formula, g9-server with %s, %s, %d VRAM checkpoint%s%s): MTP head %s%s%s\n",
           a.slots == 1 ? "one slot" : (std::to_string(a.slots) + " slots").c_str(), a.what().c_str(), ck, ck == 1 ? "" : "s", split_env().c_str(),
           !hd.path.empty() ? hd.path.c_str() : c.has_mtp ? "built-in" : "none", a.dflash.empty() ? "" : ", drafter ", a.dflash.c_str());
    for (int q8 = 0; q8 < 2; ++q8)
        for (int m = mtp ? 1 : 0; m >= 0; --m) {
            const std::string what = std::string(q8 ? "q8_0" : "f16 ") + " KV, MTP " + (m ? "on " : "off");
            try {
                fit_line(what.c_str(), fit_qwen_cards(f, c, m != 0, q8 != 0, ck, m ? hd.path : std::string(), a.slots, a.n_dev(), a.room()), a.slots, 1 << 22);
            } catch (const std::exception & e) { printf("    %s: refused: %s\n", what.c_str(), e.what()); }
        }
}

// Glimmer, f16 KV, the server's prefill chunk: one card, or the ranks of G9_TSPLIT=a,b. Without --dflash-file: no taps, then
// the 5 of a DFlash-2 drafter (its own memory not counted). Neither set: what a G9_TSPLIT=0,1 would fit, too
static void fit_report_glimmer(const GGUFFile & f, const GlimmerConfig & c, const FitArgs & a) {
    const int chunk = getenv("G9_PCHUNK") ? std::max(Glimmer::NMAX + 1, atoi(getenv("G9_PCHUNK"))) : GlimmerOptions().prefill_chunk;
    const int slots = std::min(a.slots, Glimmer::MAX_SLOTS);   // as g9-server; a drafter context each
    fit_extra = a.dflash.empty() ? 0 : a.dflash_size() + DFlash2Drafter::scratch_bytes(c.n_vocab) + slots * DFlash2Ctx::bytes() + ((size_t) 64 << 20);
    std::string vis;
    if (!a.mmproj.empty()) {   // as g9-server
        const size_t v = glimmer_vision_gpu_need_bytes(a.mmproj, glimmer_image_max_tokens());   // throws when it is no Glimmer projector
        char b[160];
        if (glimmer_vision_gpu_wanted()) {
            fit_extra += v;
            snprintf(b, sizeof b, ", %.2f GB kept on the home card for the vision tower", v / 1e9);
        } else snprintf(b, sizeof b, ", vision on the CPU (G9_VISION_GPU=1: %.2f GB of the home card)", v / 1e9);
        vis = b;
    }
    printf("  fit (estimate: the engine's own formula, g9-server with %s, %s, prefill chunk %d%s)%s%s%s:\n",
           slots == 1 ? "one slot" : (std::to_string(slots) + " slots").c_str(), a.what().c_str(), chunk, split_env().c_str(),
           a.dflash.empty() ? "" : ": drafter ", a.dflash.c_str(), vis.c_str());
    const char * ts = getenv("G9_TSPLIT");
    const bool both = !(ts && *ts);
    for (int split = 0; split < (both ? 2 : 1); ++split) {
        if (split) {
            if (a.gpu && a.n_dev() < 2) break;
            setenv("G9_TSPLIT", "0,1", 1);
        }
        for (int taps : {0, dfl2::NTAP}) {
            if (!taps && !a.dflash.empty()) continue;
            const std::string what = std::string(!both ? "" : split ? "with G9_TSPLIT=0,1, " : "one card, ") + std::to_string(taps) + " taps";
            fit_line(what.c_str(), fit_glimmer_cards(f, c, chunk, taps, a.n_dev(), a.room()), slots, c.n_ctx_train);
        }
    }
    if (both) unsetenv("G9_TSPLIT");
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g9-info MODEL.gguf [--keys] [--tensors] [--layouts] [--fit [GB[,GB..]|gpu]] [--mtp-file F|none] [--dflash-file F] [--mmproj F] [--slots N]\n"); return 1; }
    bool keys = false, tens = false, lays = false, fit = false;
    FitArgs fa;
    for (int i = 2; i < argc; ++i) {
        const std::string o = argv[i];
        const char * v = i + 1 < argc ? argv[i + 1] : nullptr;
        keys |= o == "--keys"; tens |= o == "--tensors"; lays |= o == "--layouts";
        if (o == "--fit") {
            fit = true;
            if (v && !strcmp(v, "gpu")) { fa.gpu = true; ++i; }
            else if (v && atof(v) > 0) {
                fa.gb.clear();
                for (const char * q = v; q; q = strchr(q, ',') ? strchr(q, ',') + 1 : nullptr)
                    if (atof(q) > 0) fa.gb.push_back(atof(q));
                ++i;
            }
        } else if (o == "--mtp-file" || o == "--dflash-file" || o == "--mmproj" || o == "--slots") {
            if (!v) { fprintf(stderr, "g9-info: %s needs a value\n", o.c_str()); return 1; }
            if (o == "--mtp-file") fa.mtp_file = v; else if (o == "--dflash-file") fa.dflash = v; else if (o == "--mmproj") fa.mmproj = v; else fa.slots = std::max(1, atoi(v));
            ++i;
        }
    }
    try {
        GGUFFile f;
        f.open(argv[1]);
        if (lays) { layouts(f, load_config(f)); return 0; }
        printf("%s\n  arch %s, %zu tensors, %.2f GB\n", f.path().c_str(), f.arch().c_str(), f.tensors().size(), f.file_size() / 1e9);
        for (auto & m : f.missing_files()) printf("  not found: %s (the Qwen4 n-gram table is looked for at load: G9_PLE)\n", m.c_str());
        if (keys) for (auto & k : f.keys()) if (k.rfind("tokenizer.", 0) != 0) printf("  %s = %s\n", k.c_str(), f.describe(k).c_str());
        ModelConfig mc = load_config(f);
        printf("%s\n", mc.summary().c_str());
        std::map<std::string, std::pair<size_t, int>> hist;
        size_t total = 0, unsup = 0, gap = 0;
        const bool qwen = mc.arch == Arch::QWEN35;
        for (auto & t : f.tensors()) {
            auto & h = hist[type_name(t.type)];
            h.first += t.nbytes; h.second++; total += t.nbytes;
            const bool mat = t.n_dims >= 2;
            std::string note;
            if (mat) {
                try { v4_layout(t.type, t.ne[0], t.ne[1], t.ne[2] * t.ne[3]); }
                catch (std::exception & e) { note = e.what(); unsup += t.nbytes; }
            }
            // a matrix the engine uploads (not the host-side embeddings): decode and prefill kernels (model.h)
            if (note.empty() && engine_mat(mc, t) && t.name != "per_layer_token_embd.weight" &&
                t.name != "token_embd.weight") {
                note = matrix_kernel_gap(t);
                if (!note.empty()) gap += t.nbytes;
            }
            if (tens || !note.empty())
                printf("  %-40s %-8s [%lld, %lld, %lld] %zu %s\n", t.name.c_str(), type_name(t.type), (long long) t.ne[0], (long long) t.ne[1],
                       (long long) t.ne[2], t.nbytes, note.c_str());
        }
        printf("  types:");
        for (auto & [k, v] : hist) printf(" %s %.1f%% (%d)", k.c_str(), 100.0 * v.first / total, v.second);
        printf("\n  matrices without a v4 layout: %.3f GB\n", unsup / 1e9);
        printf("  matrices without a decode or prefill kernel: %.3f GB%s\n", gap / 1e9, gap ? " (Qwen: the load stops, G9_LOAD_CHECK; else the first prompt fails)" : "");
        if (fit && !fa.mmproj.empty() && mc.arch != Arch::GLIMMER) printf("  --mmproj: counted for Muse Glimmer only\n");
        if (fit && qwen) fit_report(argv[1], f, mc.qwen, fa);
        if (fit && mc.arch == Arch::GLIMMER) fit_report_glimmer(f, mc.glim, fa);
    } catch (std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
