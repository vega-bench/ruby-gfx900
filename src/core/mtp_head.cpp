#include "mtp_head.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;

namespace g9 {

// "" when the head file fits the model, else why not
static std::string mismatch(const std::string & path, const GGUFFile & f, const QwenConfig & c, MtpHead * h) {
    GGUFFile m;
    try { m.open(path); } catch (const std::exception & e) { return std::string("unreadable (") + e.what() + ")"; }
    if (m.arch() != f.arch()) return "architecture " + m.arch() + ", the model is " + f.arch();
    const int64_t ne = m.get_int(".embedding_length", -1);
    if (ne != c.n_embd) return "n_embd " + std::to_string(ne) + ", the model has " + std::to_string(c.n_embd);
    const std::string blk = "blk." + std::to_string(c.n_layer) + ".nextn.eh_proj.weight";
    if (!m.find(blk)) return "no " + blk + " (not an MTP head for this model)";
    if (load_checks()) {   // G9_LOAD_CHECK: each head tensor's shape as the model's own (its built-in head, else its last attention layer)
        const std::string pre = "blk." + std::to_string(c.n_layer) + ".";
        int la = -1;
        for (int i = 0; i < c.n_layer; ++i) if (!c.is_recr[i]) la = i;
        for (auto & t : m.tensors()) {
            if (t.name.rfind(pre, 0) != 0) continue;
            const std::string sfx = t.name.substr(pre.size());
            const TensorInfo * r = f.find(t.name);
            if (!r && la >= 0) r = f.find("blk." + std::to_string(la) + "." + sfx);
            if (!r) continue;
            for (int d = 0; d < 4; ++d)
                if (r->ne[d] != t.ne[d]) {
                    char b[256];
                    snprintf(b, sizeof b, "%s is [%lld, %lld, %lld], the model's %s is [%lld, %lld, %lld]", t.name.c_str(), (long long) t.ne[0],
                             (long long) t.ne[1], (long long) t.ne[2], r->name.c_str(), (long long) r->ne[0], (long long) r->ne[1], (long long) r->ne[2]);
                    return b;
                }
        }
    }
    if (h) {
        h->depth = (int) m.get_int("ruby.mtp.depth", 0);
        h->gap = (float) m.get_f("ruby.mtp.gap", 0.0);
        h->vocab = (int) m.get_int("ruby.mtp.draft_vocab", 0);
    }
    return "";
}

// "" when the file is the MTP block of this NemoChonk model, else why not
static std::string nemo_mismatch(const std::string & path, const NemoChonkConfig & c, MtpHead * h) {
    GGUFFile m;
    try { m.open(path); } catch (const std::exception & e) { return std::string("unreadable (") + e.what() + ")"; }
    if (m.arch() != "nemochonk") return "architecture " + m.arch() + ", the model is nemochonk";
    const int64_t ne = m.get_int(".embedding_length", -1);
    if (ne != c.n_embd) return "n_embd " + std::to_string(ne) + ", the model has " + std::to_string(c.n_embd);
    const std::string blk = "blk." + std::to_string(c.n_layer) + ".nextn.eh_proj.weight";
    if (!m.find(blk)) return "no " + blk + " (not an MTP head for this model)";
    h->depth = (int) m.get_int("ruby.mtp.depth", 0);
    h->gap = (float) m.get_f("ruby.mtp.gap", 0.0);
    return "";
}

using HeadCheck = std::function<std::string(const std::string & path, MtpHead * h)>;   // "": the file fits the model

static MtpHead resolve_file(const std::string & model_path, const std::string & arg, bool tsplit, const HeadCheck & mismatch) {
    MtpHead h;
    if (arg == "none") { h.note = "--mtp-file none: no separate head"; return h; }
    if (!arg.empty()) {
        const std::string why = mismatch(arg, &h);
        if (!why.empty()) throw std::runtime_error("--mtp-file " + arg + ": " + why + "; not loaded");
        h.path = arg;
        return h;
    }
    std::error_code ec;
    fs::path dir = fs::path(model_path).parent_path();
    if (dir.empty()) dir = ".";
    const fs::path self = fs::weakly_canonical(model_path, ec);
    std::vector<std::string> cand;
    for (const auto & e : fs::directory_iterator(dir, ec)) {
        const std::string n = e.path().filename().string();
        if (n.size() > 9 && n.rfind("mtp-", 0) == 0 && n.compare(n.size() - 5, 5, ".gguf") == 0 && e.is_regular_file(ec) &&
            fs::weakly_canonical(e.path(), ec) != self)
            cand.push_back(e.path().string());
    }
    if (cand.empty()) return h;
    std::sort(cand.begin(), cand.end());
    if (const char * ts = getenv("G9_TSPLIT"); tsplit && ts && *ts) {
        h.note = "auto-pickup off under G9_TSPLIT (a separate head is not supported with tensor split): " + cand[0] +
                 (cand.size() > 1 ? " and others" : "") + " not loaded";
        return h;
    }
    std::vector<std::string> ok;
    MtpHead pick;
    for (const auto & p : cand) {
        MtpHead t;
        const std::string why = mismatch(p, &t);
        if (!why.empty()) { h.note += (h.note.empty() ? "" : "; ") + ("skipped " + p + ": " + why); continue; }
        ok.push_back(p);
        pick = t;
        pick.path = p;
    }
    if (ok.size() > 1) {
        std::string l;
        for (const auto & p : ok) l += (l.empty() ? "" : ", ") + p;
        h.note += (h.note.empty() ? "" : "; ") + ("several MTP head files match the model (" + l + "): none loaded, pass --mtp-file");
        return h;
    }
    if (ok.size() == 1) {
        pick.autop = true;
        pick.note = h.note;
        return pick;
    }
    return h;
}

MtpHead resolve_mtp_head(const std::string & model_path, const GGUFFile & f, const QwenConfig & c, const std::string & arg) {
    MtpHead h = resolve_file(model_path, arg, true, [&](const std::string & p, MtpHead * t) { return mismatch(p, f, c, t); });
    // Qwen3.8-27B (dense qwen35, 64 layers, n_embd 5120): gap 2 at depth >= 3. Measured on UD-IQ3_XXS, 5 prompts:
    // --mtp 3 with gap 2 beat every fixed depth on every prompt (+1.0 to +4.4 %), greedy text identical
    // --mtp auto there is depth 3 (with that gap), not 1: built-in head and the Q4_0 head file alike, one card, 150 W,
    // greedy 256 tokens (scratch/27b1c/sweep-v2-*, 17 Dec): chat 50.0 -> 49.4, code 51.5 -> 59.6, edit 54.9 -> 68.5 tok/s
    // against depth 1, same text. --mtp 1 keeps depth 1
    if (!c.moe && !c.qwen4 && c.n_layer == 64 && c.n_embd == 5120) { h.def_gap = 2.0f; h.def_depth = 3; }
    // Qwen4: --mtp auto is depth 2 with spec_ctl.h's controller (depth 1 or 2 by acceptance, plus prompt lookup); measured
    // vs fixed depth 1 on 6 workloads (scratch/q4brink/spec s4): -0.3 % (chat with thinking) to +27 % (proofreading)
    if (c.qwen4) h.def_depth = 2;
    // the 12-07 head's recorded depth 3 was picked when a 5-column pass cost a second launch over the dense matrices
    // (mv.hip mv_wide); with one launch depth 4 is faster: a replayed agent session 187 -> 193 tok/s, 5 texts 192 -> 201
    // up to 6 where drafting stops by the chance that all of a cycle's drafts hold (spec_ctl.h DraftStop; G9_MTP_JOINT=0: 4)
    if (c.qwen4 && h.depth == 3 && (!getenv("G9_MV_NC6") || atoi(getenv("G9_MV_NC6")) != 0)) {
        h.depth = h.gap > 0 && (!getenv("G9_MTP_JOINT") || atoi(getenv("G9_MTP_JOINT")) != 0) ? 6 : 4;
        h.depth_up = true;
    }
    return h;
}

MtpHead resolve_nemo_mtp_head(const std::string & model_path, const NemoChonkConfig & c, const std::string & arg) {
    MtpHead h = resolve_file(model_path, arg, false, [&](const std::string & p, MtpHead * t) { return nemo_mismatch(p, c, t); });
    h.def_depth = 3;
    return h;
}

std::string mtp_settings(const MtpHead & h, bool has_head, int depth_arg, float gap_arg, int vocab_arg, bool greedy_only,
                         bool greedy, MtpSettings & s) {
    const bool rec = !h.path.empty();   // recommendations come only from a head file in use
    const char * ds;
    if (depth_arg >= 0) { s.depth = depth_arg; ds = "--mtp"; }
    else if (depth_arg == -2) {   // --mtp auto
        if (rec && h.depth > 0) { s.depth = h.depth; s.spec = false; ds = h.depth_up ? "auto: the head file's 3, raised" : "auto: the head file's"; }
        else { s.depth = has_head ? (h.def_depth > 0 ? h.def_depth : 1) : 0; ds = has_head ? "auto" : "auto: no head"; }
    } else if (rec && h.depth > 0 && (!greedy_only || greedy)) { s.depth = h.depth; s.spec = false; ds = h.depth_up ? "the head file's 3, raised" : "the head file's"; }
    else if (rec && h.depth > 0) { s.depth = 0; ds = "off: MTP here is greedy, pass --temp 0 or --mtp"; }
    else { s.depth = 0; ds = "default"; }
    if (!has_head) s.depth = 0;
    const char * gs;
    if (gap_arg >= 0) { s.gap = gap_arg; gs = "--mtp-gap"; }
    else if (getenv("G9_MTP_GAP")) { s.gap = (float) atof(getenv("G9_MTP_GAP")); gs = "G9_MTP_GAP"; }
    else if (rec && h.gap > 0) { s.gap = h.gap; gs = "the head file's"; }
    else if (h.def_gap > 0 && s.depth >= 3) { s.gap = h.def_gap; gs = "the model's default at depth >= 3"; }
    else { s.gap = 0; gs = "off"; }
    const char * vs;
    if (vocab_arg >= 0) { s.vocab = vocab_arg; vs = "--draft-vocab"; }
    else if (getenv("G9_MTP_VOCAB")) { s.vocab = std::max(0, atoi(getenv("G9_MTP_VOCAB"))); vs = "G9_MTP_VOCAB"; }
    else if (rec && h.vocab > 0) { s.vocab = h.vocab; vs = "the head file's"; }
    else { s.vocab = 0; vs = "full"; }
    std::string head = rec ? h.path + (h.autop ? " (found next to the model)" : " (--mtp-file)") : has_head ? "built-in" : "none";
    char b[256];
    snprintf(b, sizeof b, " | depth %d (%s), gap %g (%s), draft vocab %d (%s)%s", s.depth, ds, s.gap, gs, s.vocab, vs,
             !s.spec && h.def_depth > 0 ? ", controller off (the head file's settings)" : "");
    std::string r = "MTP head: " + head + b;
    if (!h.note.empty()) r += "\n  " + h.note;
    return r;
}

} // namespace g9
