// g9-info MODEL.gguf [--keys] [--tensors] [--layouts] [--fit [GB[,GB..]|gpu]] [--mtp-file F|none] [--dflash-file F] [--mmproj F] [--slots N]:
// config from metadata, type histogram, kernel coverage.
// --fit [GB]: the VRAM fit check's figures on the CPU (weights, buffers, KV a token, MTP head as the engine would load it)
//   and the most context that fits in GB free a card, as g9-server (default 16 GiB less 0.2 GB, as ruby pull: an
//   estimate of a 16 GB card's free memory). GB,GB: the free memory of card 0, card 1, ..; gpu: read from the cards, which
//   gives the server's own number. It is the server's check itself (fit_qwen_cards / fit_glimmer_cards), so it follows the same
//   environment: G9_RSPLIT, G9_TSPLIT, G9_SPLIT (a line a card; the card with the least room decides), G9_KV_HOST, G9_CKPT_VRAM, ..
//   A split may list 2 to 8 cards (G9_RSPLIT=0,1,2,3); a layer split's cards are shown with their layers [first, end), and
//   without cuts (G9_SPLIT=0,1,2, not 0,1,2:16,32) with those that fit the most context.
//   NemoChonk (fit_nemo_cards; G9_RSPLIT, G9_NEMO_UB, G9_KV, G9_EXP_CACHE_PCT / _GB): also how many experts HBM2 has room for and
//   how much host memory (GTT) the others take, at the default context and at the largest.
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
#include "gemma4.h"
#include "repack.h"
#include "model.h"
#include "mv.h"
#include "qwen35.h"
#include "inkling.h"
#include "glimmer.h"
#include "nemochonk.h"
#include "cascade.h"
#include "planner.h"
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
    if (mc.arch == Arch::INKLING) return inkling_is_mat(t);
    if (mc.arch == Arch::GEMMA4) return t.n_dims >= 2 && t.name.find(".ffn_gate_inp.") == std::string::npos;
    return false;
}

static void layouts(const GGUFFile & f, const ModelConfig & mc) {
    const bool qwen = mc.arch == Arch::QWEN35 || mc.arch == Arch::GLIMMER;   // Glimmer: dense, one visit a block
    const bool ink = mc.arch == Arch::INKLING;
    const bool nemo = mc.arch == Arch::NEMOCHONK;
    const bool flint = mc.arch == Arch::FLINT;
    std::map<int, int> visits;   // block -> evaluations a token
    if (ink) for (int b : mc.ink.eval_block()) visits[b]++;
    const bool tied = f.find("output.weight") == nullptr;
    const int used = qwen ? (mc.qwen.moe ? mc.qwen.n_expert_used : 1)
                   : nemo ? mc.nemo.n_expert_used
                   : flint ? mc.flint.n_expert_used
                   : mc.ink.n_expert_used;
    const char * aname = mc.arch == Arch::GLIMMER ? "muse-glimmer"
                       : qwen ? (mc.qwen.qwen4 ? "qwen4" : "qwen35")
                       : nemo ? "nemochonk"
                       : flint ? "flint" : "inkling";
    printf("# arch %s tied %d n_expert_used %d\n", aname, tied ? 1 : 0, used);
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
        const char * role = b < 0 ? "head"
                          : ((mc.arch == Arch::QWEN35 && b >= mc.qwen.n_layer) || (nemo && b >= mc.nemo.n_layer)) ? "mtp" : "trunk";
        const int64_t n_mat = t.ne[2] * t.ne[3];
        const int vis = (b < 0 || !ink) ? 1 : visits.count(b) ? visits[b] : 0;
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
    int n_given() const { return gpu ? n_dev() : (int) gb.size(); }   // cards whose free memory is known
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

// "0,1,2,3"
static std::string first_cards(int n) {
    std::string s;
    for (int i = 0; i < n; ++i) s += (i ? "," : "") + std::to_string(i);
    return s;
}

// "two cards", "4 cards", "8 ranks on 2 cards"
static std::string n_cards(const FitCards & fc) {
    const int n = (int) fc.c.size(), r = fc.n_ranks();
    const std::string s = n == 1 ? "one card" : n == 2 ? "two cards" : std::to_string(n) + " cards";
    return r > n ? std::to_string(r) + " ranks on " + s : s;
}

// "f16  KV, MTP on : .."; several cards: the most that fits, then a line a card
static void fit_line(const char * what, const FitCards & fc, int slots, int cap) {
    const int mx = std::min(fc.max_ctx(slots), cap);
    auto figures = [&](const FitPlan & p) {
        printf("weights %.2f GB + buffers %.2f GB + KV %.1f KiB a token", p.weights / 1e9, (p.fixed + (size_t) slots * p.per_slot) / 1e9,
               (p.per_token * slots + p.per_token_all) / 1024.0);
    };
    if (fc.n_ranks() == 1) {
        printf("    %s: ", what); figures(fc.c[0].p); printf(": most that fits --ctx %d\n", mx);
        return;
    }
    printf("    %s: most that fits --ctx %d (card %d decides)", what, mx, fc.c[fc.tight(slots)].dev);
    if (fc.n_ranks() > 2) printf(", %s, %s", fc.kind, n_cards(fc).c_str());
    if (fc.split_k) {
        printf(", %s = ", fc.split_cuts.size() == 1 ? "K" : "cuts");
        for (size_t i = 0; i < fc.split_cuts.size(); ++i) printf("%s%d", i ? "," : "", fc.split_cuts[i]);
        if (fc.k_chosen) printf(" chosen");
    }
    printf("\n");
    for (const FitCard & x : fc.c) {
        printf("      card %d (%s%s%s): ", x.dev, x.role.c_str(), fc.split_k ? ", layers " : "", fc.layers(x).c_str()); figures(x.p);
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

// Glimmer, G9_GL_KV, the server's prefill chunk: one card, or the ranks of G9_TSPLIT=a,b[,...]. Without --dflash-file: no taps,
// then the 5 of a DFlash-2 drafter (its own memory not counted). Neither set: what a G9_TSPLIT=0,1 would fit, too, and with
// 4 cards G9_TSPLIT=0,1,2,3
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
    const KvQuantType gl_kv = fit_glimmer_kv("");
    printf("  fit (estimate: the engine's own formula, g9-server with %s, %s, %s KV, prefill chunk %d%s)%s%s%s:\n",
           slots == 1 ? "one slot" : (std::to_string(slots) + " slots").c_str(), a.what().c_str(), fit_glimmer_kv_name(gl_kv), chunk, split_env().c_str(),
           a.dflash.empty() ? "" : ": drafter ", a.dflash.c_str(), vis.c_str());
    const char * ts = getenv("G9_TSPLIT");
    const bool both = !(ts && *ts);
    std::vector<int> splits = {0};   // cards of a G9_TSPLIT to try; 0: as it is set
    if (both && !(a.gpu && a.n_dev() < 2)) splits.push_back(2);
    if (both && a.n_given() >= 4) splits.push_back(4);
    for (int split : splits) {
        const std::string list = first_cards(split);
        if (split) setenv("G9_TSPLIT", list.c_str(), 1);
        for (int taps : {0, dfl2::NTAP}) {
            if (!taps && !a.dflash.empty()) continue;
            const std::string what = (!both ? "" : split ? "with G9_TSPLIT=" + list + ", " : "one card, ") + std::to_string(taps) + " taps";
            try {
                fit_line(what.c_str(), fit_glimmer_cards(f, c, chunk, taps, a.n_dev(), a.room()), slots, c.n_ctx_train);
            } catch (const std::exception & e) { printf("    %s: refused: %s\n", what.c_str(), e.what()); }
        }
    }
    if (both) unsetenv("G9_TSPLIT");
}

// NemoChonk: one slot, G9_KV, the MTP block as g9-server picks it (--mtp-file F, else the one beside the model; none: no drafts).
// The cards as the engine picks them: G9_RSPLIT, else two when two are visible (gpu) or given (GB,GB). Without G9_RSPLIT and with
// one figure: one card, then two of that size; with 4 or 8 cards: a G9_RSPLIT over them, too
static void fit_report_nemo(const char * path, const GGUFFile & f, const NemoChonkConfig & c, const FitArgs & a) {
    const int ub = fit_nemo_ubatch(), cap = c.n_ctx_train > 0 ? c.n_ctx_train : 1 << 22;
    FitNemoOpts o;
    o.kv = fit_nemo_kv("");
    o.mtp_path = resolve_nemo_mtp_head(path, c, a.mtp_file).path;
    if (!o.mtp_path.empty()) o.spec_max = NEMO_SPEC_COLS;
    std::string env;
    for (const char * v : {"G9_RSPLIT", "G9_EXP_CACHE_PCT", "G9_EXP_CACHE_GB", "G9_NEMO_MTP_GTT"})
        if (const char * e = getenv(v); e && *e) env += std::string(", ") + v + "=" + e;
    printf("  fit (estimate: the engine's own formula, g9-server with one slot, %s, prefill chunk %d%s): %s KV, %s%s\n", a.what().c_str(), ub, env.c_str(),
           fit_nemo_kv_name(o.kv), o.mtp_path.empty() ? "no MTP head" : "MTP head ", o.mtp_path.c_str());
    const char * rs = getenv("G9_RSPLIT");
    struct Run { int nd; std::string split; };   // what fit_nemo_cards is told is visible (0: not checked), a G9_RSPLIT to try
    std::vector<Run> runs;
    if (a.gpu) runs = {{a.n_dev(), ""}};
    else if (rs && *rs) runs = {{0, ""}};
    else if (a.gb.size() >= 2) runs = {{2, ""}};
    else runs = {{1, ""}, {2, ""}};
    if (!(rs && *rs))
        for (int n : {4, 8}) if (a.n_given() >= n) runs.push_back({0, first_cards(n)});
    for (const Run & run : runs) {
        if (!run.split.empty()) setenv("G9_RSPLIT", run.split.c_str(), 1);
        const std::string with = run.split.empty() ? "" : "with G9_RSPLIT=" + run.split + ", ";
        try {
            const FitCards fc = fit_nemo_cards(f, c, ub, run.nd, a.room(), o);
            const int mx = std::min(fc.max_ctx(1), cap), R = fc.n_ranks();
            const char * each = R > (int) fc.c.size() ? "rank" : "card";
            const FitNemoExperts e0 = fit_nemo_experts(c, fc, 0, o);
            if (R == 1) printf("    one card: most that fits --ctx %d\n", mx);
            else printf("    %s%s (%s): most that fits --ctx %d (card %d decides)\n", with.c_str(), n_cards(fc).c_str(), fc.kind, mx, fc.c[fc.tight(1)].dev);
            for (const FitCard & x : fc.c) {
                const size_t pool = e0.set ? e0.hbm_bytes * x.ranks.size() : 0;
                printf("      card %d", x.dev);
                if (x.ranks.size() > 1) printf(" (%s)", x.role.c_str());
                printf(": trunk weights %.2f GB + ", (x.p.weights - pool) / 1e9);
                if (pool) printf("experts %.2f GB + ", pool / 1e9);
                printf("buffers %.2f GB + KV %.1f KiB a token, %.2f GB free\n", (x.p.fixed + x.p.per_slot) / 1e9, (x.p.per_token + x.p.per_token_all) / 1024.0, x.p.free / 1e9);
            }
            if (mx <= 0) printf("      does not fit\n");
            const int def = std::min(mx, NemoOptions().n_ctx);
            for (int ctx : {def, mx}) {
                if (mx <= 0) break;
                const FitNemoExperts e = fit_nemo_experts(c, fc, ctx, o);
                const double G = 1ULL << 30;
                printf("      --ctx %d%s: %d of %d experts a layer in HBM2 (%.1f%%): %.2f GiB HBM2 + %.2f GiB GTT a %s", ctx, ctx == mx ? " (max)" : " (default)",
                       e.hbm, e.n_expert, e.pct(), e.hbm_bytes / G, e.gtt_bytes / G, each);
                if (R > 1) printf(" (%.2f GiB of host memory in all)", R * e.gtt_bytes / G);
                printf("\n");
                if (def == mx) break;
            }
        } catch (const std::exception & e) { printf("    %s%s: refused: %s\n", with.c_str(), run.nd == 1 ? "one card" : "cards", e.what()); }
        if (!run.split.empty()) unsetenv("G9_RSPLIT");
    }
}

// a tensor NemoChonk reads but does not run through the matvec kernels: "" when it loads as the engine wants it, else why not.
// The routed experts go into its own MX4 layout (repack_mxfp4_slice), MTP blocks are not loaded, the rest are fp32 arrays
static bool nemo_not_mat(const NemoChonkConfig & c, const TensorInfo & t, std::string & note) {
    const int b = blk_index(t.name);
    if (b >= c.n_layer) return true;
    if (t.name.find("ffn_up_exps") != std::string::npos || t.name.find("ffn_down_exps") != std::string::npos) {
        if (t.type != GGML_TYPE_MXFP4) note = std::string("NemoChonk's experts must be MXFP4, not ") + type_name(t.type);
        else if (t.ne[0] % 128 || t.ne[1] % 64) note = "MXFP4 experts: rows of a multiple of 128 weights, in groups of 64, only";
        return true;
    }
    return !nemochonk_is_mat(t);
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
        if (lays) {
            ModelConfig lm = load_config(f);
            if (lm.arch == Arch::GEMMA4) { printf("gemma4: tensor layouts are not classified\n"); return 0; }
            layouts(f, lm);
            return 0;
        }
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
            if (mc.arch == Arch::NEMOCHONK && nemo_not_mat(mc.nemo, t, note)) {
                if (!note.empty()) gap += t.nbytes;
            } else if (mat) {
                try { v4_layout(t.type, t.ne[0], t.ne[1], t.ne[2] * t.ne[3]); }
                catch (std::exception & e) { note = e.what(); unsup += t.nbytes; }
            }
            // a matrix the engine uploads (not the host-side embeddings): decode and prefill kernels (model.h)
            if (note.empty() && engine_mat(mc, t) && !(mc.arch == Arch::NEMOCHONK && blk_index(t.name) >= mc.nemo.n_layer) && t.name != "per_layer_token_embd.weight" &&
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
        if (fit && mc.arch == Arch::NEMOCHONK) fit_report_nemo(argv[1], f, mc.nemo, fa);
        if (fit && mc.arch == Arch::GEMMA4) {
            const auto show = [&](const FitCards & fc, const char * tag) {
                if (fc.c.size() > 1) {
                    printf("  gemma4 (mtp %s, %s, %zu cards):\n", tag, fc.kind ? fc.kind : "split", fc.c.size());
                    for (const auto & card : fc.c) {
                        FitPlan p = card.p;
                        if (!fa.gb.empty()) {
                            const double gb = fa.gb[std::min<size_t>(card.dev >= 0 ? (size_t) card.dev : 0, fa.gb.size() - 1)];
                            p.free = p.total = (size_t) (gb * 1e9);
                        } else if (!fa.gpu && p.free == 0) {
                            p.free = p.total = (size_t) (15.8 * 1e9);
                        }
                        const int ctx = std::min(mc.gemma.n_ctx_train, p.max_ctx(1));
                        printf("    card %d (%s): weights %.2f GB, fixed %.2f GB, kv %.1f KiB/tok, max ctx %d on %.1f GB\n",
                               card.dev, card.role.c_str(), p.weights / 1e9, p.fixed / 1e9,
                               p.per_token / 1024.0, ctx, p.free / 1e9);
                    }
                    return;
                }
                FitPlan p = fc.c.empty() ? Gemma4::fit(f, mc.gemma, false) : fc.c[0].p;
                const double gb = fa.gb.empty() ? (fa.gpu ? device_free_bytes() / 1e9 : 15.8) : fa.gb[0];
                const size_t free_b = fa.gpu ? device_free_bytes() : (size_t) (gb * 1e9);
                p.free = free_b; p.total = free_b;
                const int ctx = std::min(mc.gemma.n_ctx_train, p.max_ctx(1));
                printf("  gemma4 (mtp %s): weights %.2f GB, fixed %.2f GB, kv %.1f KiB/tok, max ctx %d on %.1f GB\n",
                       tag, p.weights / 1e9, p.fixed / 1e9, p.per_token / 1024.0, ctx, gb);
            };
            show(Gemma4::fit_cards(f, mc.gemma, fa.gpu), "off");
            if (const std::string path = Gemma4::find_draft(argv[1], mc.gemma, ""); !path.empty()) {
                GGUFFile head;
                head.open(path);
                show(Gemma4::fit_cards(f, mc.gemma, fa.gpu, &head), "on ");
            }
        }
        if (fit && Cascade::matches(mc)) {
            const auto fc = Cascade::fit_cards(f, mc, fa.gpu);
            if (fc.c.size() > 1) {
                printf("  cascade3 (%s, %zu cards):\n", fc.kind ? fc.kind : "split", fc.c.size());
                for (const auto & card : fc.c) {
                    FitPlan p = card.p;
                    if (!fa.gb.empty()) {
                        const double gb = fa.gb[std::min<size_t>(card.dev >= 0 ? (size_t) card.dev : 0, fa.gb.size() - 1)];
                        p.free = p.total = (size_t) (gb * 1e9);
                    } else if (!fa.gpu && p.free == 0) {
                        p.free = p.total = (size_t) (15.8 * 1e9);
                    }
                    const int ctx = std::min(mc.qwen.n_ctx_train, p.max_ctx(1));
                    printf("    card %d (%s): weights %.2f GB, fixed %.2f GB, state %.1f MiB, kv %.1f KiB/tok, max ctx %d on %.1f GB\n",
                           card.dev, card.role.c_str(), p.weights / 1e9, p.fixed / 1e9,
                           p.per_slot / (1024.0 * 1024.0), p.per_token / 1024.0, ctx, p.free / 1e9);
                }
            } else {
                std::vector<const TensorInfo *> tensors;
                const size_t bytes = Cascade::validate(f, mc, tensors);
                const size_t free_b = fa.gpu ? device_free_bytes() : (size_t) ((fa.gb.empty() ? 15.8 : fa.gb[0]) * 1e9);
                auto plan = plan_memory(mc, bytes, free_b, 0, 1, KvType::F16, 0);
                printf("  %s\n", plan.summary().c_str());
            }
        }
    } catch (std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
