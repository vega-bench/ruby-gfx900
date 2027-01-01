// g9-server MODEL.gguf [--host H] [--port P] [--ctx N] [--mtp D] [--mtp-file F] [--alias NAME] [--no-think]
//                 [--kv q8_0] [--api-key KEY | --api-key-file F] [--slots N] [--batch-max B] [--mmproj F]
//                 [--video-fps F] [--video-max-frames N] [--video-dir DIR]
//                 [--chat-template TEXT|FILE|chatml | --chat-template-file F] [--chat-template-kwargs JSON]
// Listens on 127.0.0.1 unless --host says otherwise; with an API key every route but /health needs "Authorization: Bearer KEY".
// OpenAI-compatible HTTP server on ruby: GET /health, GET /metrics, GET /v1/models, POST /v1/chat/completions (streaming SSE and
// not), POST /v1/responses (OpenAI Responses, stateless: Codex CLI) and /v1/responses/input_tokens. Chat template, tool
// calls and the reasoning split come from llama.cpp common/chat (Jinja + its output parser + its streaming diffs), so they behave as in llama-server. --slots N (default 1): up to N requests decode at once,
// each in its own slot with its own KV cache of --ctx tokens (so N x the KV memory), batched in steps of at most
// --batch-max columns (default 4; Qwen4: the slot count, up to 8); more wait. Throughput is best at up to 4 slots
// (Qwen4: up to 8). A slot keeps its tokens; a request
// sharing a prefix continues from it, else the longest saved checkpoint of the slot's recurrent state (taken after
// each prompt) is restored. --mtp D: a request running alone decodes with MTP (greedy at temperature 0, sampled MTP
// above); slots sharing the GPU take MTP cycles in turn or plain steps together, whichever is faster, and go on
// while another slot reads its prompt. --mmproj F: image input (OpenAI image_url content parts, data: URLs): the vision encoder runs in the request's thread (a repeated image comes from
// Vision's encoder cache, keyed by the file's SHA-256), the image rows go through
// our prefill (Qwen35::prefill_embd); an image's rows take hash-derived negative ids in the slot's tokens, so a
// later request with the same image reuses them like text. Video (video_url parts: a data: URL, or a file under
// --video-dir; Qwen3-VL style projectors, ffmpeg on PATH): frames sampled at --video-fps (default 2) up to
// --video-max-frames (default 64; per request "fps" / "max_frames" in the video_url object), fewer if the context is
// short, encoded in pairs with timestamps (src/text/video.h). /v1/models meta.video says whether video works.
// Inkling 2 Mini files (arch inkling2_loop) run on InkEngine: one sequence at a time (requests queue), the prompt in
// chunks (Inkling::forward), plain sampling; prefix reuse and checkpoints (conv states + SWA rings, ~0.2 GB each)
// as a Qwen slot. --slots N (2 .. 8): InkSlots, up to N requests decoding together (Inkling::decode_batch), each slot
// its own KV cache of --ctx tokens; each column of a batched step runs decode's kernels, so a reply is the one it would
// get alone. --mtp is refused. --mmproj (still images, any --slots): the rows
// enter at ordinary sequential positions after the input norm (Inkling::forward_rows); a span is reused whole (its
// image SHA-256 and row count) or recomputed.
// Muse Glimmer 1.5 files (arch muse-glimmer) run on GlimmerEngine, or with --slots N (2 .. 8) on GlimmerSlots (g9-server-glimmer.inc), one card or a
// tensor split (G9_TSPLIT=a,b[,...]), prompts rendered by src/text/glimmer_chat (no Jinja; tool calls in ATEM XML, reasoning_effort / Claude
// Code's output_config.effort, defer_loading tools left out of the system prompt), lossless speculative decoding from prompt
// lookups (G9_LOOKUP_STRIP) and the DFlash-2 drafter (--dflash-file F, or an --mtp-file of architecture dflash; --dflash-n-max
// N, default 15; --mtp 0: off), images through the ViT-G/14 encoder of a muse-glimmer-1.5 --mmproj (on
// the home card with G9_VISION_GPU, the default of a gfx900 build, else on the CPU).
// NemoChonk files (arch nemochonk) run on NemoEngine: one slot, one card or several (G9_RSPLIT=a,b[,...]), text only, --kv f16, q8_0 or
// rotor4 (or G9_KV). Lossless speculative decoding, greedy and sampled: copies from the context and from earlier replies
// (G9_LOOKUP_STRIP, G9_NGRAM_STACK), else drafts of the MTP block in --mtp-file or in the one mtp-*.gguf next to the model
// (--mtp auto, the default: 3 a cycle; --mtp 0: no drafts of either kind). Prompt checkpoints, --sys-checkpoint, --edit-checkpoint and
// --chat-resume as for Qwen, on any number of cards.
// --cards LIST (or G9_CARDS): replicas of the model behind one server, each request on one of them (class Cards). a,b: a whole model on
// each card (Qwen). 'a,b;c,d': a model split over the cards of each group (Qwen4 and NemoChonk: G9_RSPLIT, Muse Glimmer and Qwen3.8-27B:
// G9_TSPLIT; the group takes the variable's place). --slots N: N in all, shared out over the replicas.
#include "httplib.h"
#include <nlohmann/json.hpp>
#include "chat.h"
#include "g9-server-gauge.h"
#include "common.h"
#include "gguf_file.h"
#include "config.h"
#include "qwen35.h"
#include "inkling.h"
#include "flint.h"
#include "flint_spec.h"
#include "nemochonk.h"
#include "gemma4.h"
#include "cascade.h"
#include "text.h"
#include "ckpt.h"
#include "base_cache.h"
#include "img_ident.h"
#include "vision.h"
#include "g9-stream.h"
#include "g9-server-guard.h"
#include "g9-rag.h"   // --embed / --rerank (embeddings and reranking, off by default)
#include "g9-api.h"
#include "json-schema-to-grammar.h"
#include "fit.h"
#include "cards.h"
#include "mtp_head.h"
#include "spec_ctl.h"
#include "read_order.h"
#include "ngram_pool.h"
#include "repo_index.h"
#include "g9-grammar-spec.h"
#include "dfl_ctl.h"
#include "../src/models/qwen4-35b-a3b/dflash2.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <atomic>
#include <csignal>
#include <sys/stat.h>
#include <condition_variable>
#include <deque>
#include <thread>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <list>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>
#include <cmath>
#include <glob.h>
#include <sys/resource.h>
#include <random>

using namespace g9;
using json = nlohmann::ordered_json;
using clk = std::chrono::steady_clock;
#include "g9-server-video.h"

// an image in a prompt: its rows are T[at .. at + nx * ny) (negative ids), embd holds them (n_embd floats each)
struct ImgSpan {
    int at = 0, nx = 0, ny = 0;   // rows nx * ny; seq: rows at ordinary sequential positions (Inkling), nx = rows, ny = 1
    bool seq = false;
    std::string id;               // the image file's SHA-256 (Vision), the span's full identity with at and its rows
    std::shared_ptr<const std::vector<float>> embd;
};
struct GenReq {
    SamplerParams sp;
    int max_tokens = 4096;
    int logprobs = -1;           // >= 0: record each generated token's log-probability and this many alternatives
    std::vector<std::string> stop;
    std::vector<ImgSpan> imgs;   // in order
    int enc_hits = 0;            // images taken from Vision's encoder cache (encoder reuse; decoder-prefix reuse is GenOut)
    std::vector<int32_t> keep;   // sorted: control tokens printed into the reply (the template's preserved tokens)
    std::shared_ptr<const common_chat_params> grammar;   // tools with tool_choice auto: its lazy tool-call grammar
    // Inkling, tool_choice required: a text block, or a second thinking block, opens a tool block instead
    int32_t ink_call = -1, ink_text = -1, ink_think = -1;   // <|content_invoke_tool_json|>, <|content_text|>, <|content_thinking|>
    bool think_room = false, think_open = false;   // G9_THINK_ROOM: close the thinking early enough to leave room for the answer
    int think_max = 0;           // the client's own thinking budget (0: none)
    std::string think_msg;       // the sentence that closes the thinking (reasoning_budget_message, else G9_THINK_WRAP)
    int32_t think_start = -1, think_end = -1;
    // Muse Glimmer: the message the prompt left open (Rendered::prefilled_recipient), and what closes the reasoning at its
    // budget (with think_room, think_max): the sentence and the delimiters after it
    std::string gl_recipient;
    std::vector<int32_t> gl_wrap;
    int tool_prefix = 0;         // before a generation suffix the next turn can omit
    int sys_end = 0;             // --sys-checkpoint: prompt tokens of the system prompt and tools (0: none found)
    std::shared_ptr<std::atomic<bool>> gone;   // streaming: set once the client has left (KeepAlive)
    // whose request it is (session_key(); empty: no session). Muse Glimmer with G9_GL_PREFIX_SHARE=session copies a prompt
    // prefix from another slot only for the session that put it there (g9-share.h)
    std::string session;
};
// The request's session key: the X-Ruby-Session header as it came (empty: none). The one place that reads it.
static std::string session_key(const httplib::Request & rq) { return rq.get_header_value("X-Ruby-Session"); }

// RFC 4648 base64 (padding optional, whitespace skipped); throws on other characters
std::string b64_decode(const std::string & s) {
    std::string out;
    out.reserve(s.size() * 3 / 4);
    uint32_t acc = 0; int nb = 0;
    for (unsigned char c : s) {
        int v;
        if (c >= 'A' && c <= 'Z') v = c - 'A'; else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
        else if (c >= '0' && c <= '9') v = c - '0' + 52; else if (c == '+' || c == '-') v = 62; else if (c == '/' || c == '_') v = 63;
        else if (c == '=') break; else if (isspace(c)) continue; else throw std::runtime_error("bad base64 in an image data URL");
        acc = (acc << 6) | (uint32_t) v; nb += 6;
        if (nb >= 8) { nb -= 8; out.push_back((char) ((acc >> nb) & 0xFF)); }
    }
    return out;
}
struct TokLogprob {
    int32_t id = 0;
    float lp = 0.f;
    std::vector<std::pair<int32_t, float>> top;   // the most likely tokens, best first
};
struct GenOut {
    std::vector<TokLogprob> lps;   // GenReq::logprobs >= 0: one a generated token
    std::string text, finish = "stop";
    std::string stop_word;   // the request's stop string that ended the reply, if one did
    int n_prompt = 0, n_gen = 0, n_reused = 0, cycles = 0, accepted = 0;
    struct Drafts { int cycles = 0, tokens = 0, kept = 0; } by[3];   // cycles / accepted by who drafted: MTP head, prompt lookup, DFlash2
    int img_rows = 0, img_rows_reused = 0, enc_hits = 0;   // image rows in the prompt / in the reused decoder prefix
    double t_prompt = 0, t_gen = 0;
};

// length of the valid UTF-8 prefix of s (a piece may end inside a multi-byte character)
static size_t utf8_ok(const std::string & s) {
    size_t i = s.size(), back = 0;
    while (i > 0 && back < 4) {
        const unsigned char c = (unsigned char) s[i - 1];
        if ((c & 0xC0) != 0x80) {   // a lead byte (or ASCII): is its sequence complete?
            const size_t need = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
            return back + 1 >= need ? s.size() : i - 1;
        }
        --i; ++back;
    }
    return s.size();
}

// logprobs: token t's log-probability under the model's raw logits (log-softmax, temperature 1, before any sampler or
// grammar), and the n most likely tokens with theirs
static TokLogprob token_logprob(const float * lg, int V, int32_t t, int n) {
    double mx = lg[0];
    for (int i = 1; i < V; ++i) mx = std::max(mx, (double) lg[i]);
    double s = 0;
    for (int i = 0; i < V; ++i) s += std::exp((double) lg[i] - mx);
    const double lse = mx + std::log(s);
    TokLogprob r;
    r.id = t;
    r.lp = (float) (lg[t] - lse);
    n = std::min(n, V);
    if (n > 0) {
        std::vector<int32_t> ix(V);
        for (int i = 0; i < V; ++i) ix[i] = i;
        std::partial_sort(ix.begin(), ix.begin() + n, ix.end(), [lg](int32_t a, int32_t b) { return lg[a] > lg[b]; });
        for (int i = 0; i < n; ++i) r.top.push_back({ix[i], (float) (lg[ix[i]] - lse)});
    }
    return r;
}
// Claude Code's Read tool (and cat -n) number every line of a file it shows ("     1→import json", "     1\timport json"),
// and a reply that writes the file out again (Write, Edit, a code block) leaves the numbers out: the long lookups
// (LookupCtl) then never match more than one line of the prompt, and every line's end and start is a broken draft. The
// numbered runs of the prompt (3 or more lines numbered n, n + 1, ...) without their numbers, tokenized on their own and
// put end to end with -1 between them, are a second place for those lookups (G9_LOOKUP_STRIP, default on; 0: off). It only
// picks drafts: the replies are the same.
// The same for (G9_LOOKUP_STRIP=1: not these) grep -n's "12:text" / "12-text" and "path:12:text" / "path-12-text" (3 or more
// such lines, the numbers rising within a file; lines next to each other in the file stay together) and a unified diff's
// hunks, once as the new file has them and once as the old one had.
static std::vector<int32_t> lookup_strip(const Text & tx, const std::vector<int32_t> & T) {
    std::vector<int32_t> alt;
    static const int on = getenv("G9_LOOKUP_STRIP") ? atoi(getenv("G9_LOOKUP_STRIP")) : 2;
    if (!on || T.size() < 16) return alt;
    static const std::vector<std::string> pc = [&] {
        std::vector<std::string> v(tx.n_vocab());
        for (int i = 0; i < (int) v.size(); ++i) v[i] = tx.piece(i);
        return v;
    }();
    std::string s;
    s.reserve(T.size() * 4);
    for (int32_t t : T) if (t >= 0) s += t < (int32_t) pc.size() ? pc[t] : tx.piece(t); else if (s.empty() || s.back() != '\n') s += '\n';   // an image's rows (negative ids) end a numbered run
    static const char * arrow = "\xe2\x86\x92";   // U+2192
    if (on < 2 && s.find(arrow) == std::string::npos && s.find('\t') == std::string::npos) return alt;
    auto put = [&](const std::string & seg) {
        if (seg.empty()) return;
        const std::vector<int32_t> v = tx.tokenize(seg, false, false);
        if (!alt.empty()) alt.push_back(-1);
        alt.insert(alt.end(), v.begin(), v.end());
    };
    std::string seg;
    int nl = 0;
    long prev = -2;
    auto flush = [&] {
        if (nl >= 3) put(seg);
        seg.clear(); nl = 0; prev = -2;
    };
    std::vector<std::string> gs;   // grep: the stretches of lines that follow each other
    std::string gp;                // the file of the last line
    int gl = 0;
    long gn = -2;
    auto gflush = [&] {
        if (gl >= 3) for (auto & x : gs) put(x);
        gs.clear(); gp.clear(); gl = 0; gn = -2;
    };
    std::string dn, dold;             // a diff hunk: the new file's lines, the old one's
    int dl = 0;
    bool hunk = false, del = false;
    auto dflush = [&] {
        if (dl >= 3) { put(dn); if (del) put(dold); }
        dn.clear(); dold.clear(); dl = 0; hunk = del = false;
    };
    const auto digit = [&](size_t i) { return s[i] >= '0' && s[i] <= '9'; };
    // "12:" / "12-" at i, or "path:12:" / "path-12-": the number, the text's start, the path
    const auto grep = [&](size_t i, size_t e, std::string & path, size_t & body) -> long {
        const auto num = [&](size_t k, char sep) -> long {
            size_t d = k;
            while (d < e && d - k < 8 && digit(d)) ++d;
            if (d == k || d >= e || (sep ? s[d] != sep : s[d] != ':' && s[d] != '-')) return -1;
            body = d + 1;
            return atol(s.c_str() + k);
        };
        path.clear();
        if (i >= e) return -1;
        if (digit(i)) if (const long v = num(i, 0); v >= 0) return v;
        if (!gp.empty() && e - i > gp.size() + 2 && s.compare(i, gp.size(), gp) == 0) {
            const char c = s[i + gp.size()];
            if (c == ':' || c == '-') if (const long v = num(i + gp.size() + 1, c); v >= 0) { path = gp; return v; }
        }
        for (const char c : {':', '-'}) {   // a name may hold "-2-" itself: the form with colons first
            size_t name = i; bool dot = false, slash = false;
            for (size_t k = i; k + 2 < e && k - i < 512 && s[k] != ' ' && s[k] != '\t'; ++k) {
                if (s[k] == '/') { slash = true; dot = false; name = k + 1; }
                if (s[k] == '.' && k > name) dot = true;
                if ((c == ':' ? dot || slash : dot) && k > i && s[k] == c && digit(k + 1))
                    if (const long v = num(k + 1, c); v >= 0) { path = s.substr(i, k - i); return v; }
            }
        }
        return -1;
    };
    for (size_t i = 0; i < s.size();) {
        size_t e = s.find('\n', i);
        if (e == std::string::npos) e = s.size();
        size_t k = i, d;
        while (k < e && s[k] == ' ') ++k;
        for (d = k; d < e && s[d] >= '0' && s[d] <= '9'; ++d) {}
        long num = -1;
        size_t body = 0;
        if (d > k && d - k <= 9) {
            if (e - d >= 3 && s.compare(d, 3, arrow) == 0) body = d + 3;
            else if (d < e && s[d] == '\t' && d - i >= 6) body = d + 1;   // cat -n: "%6d\t"
            if (body) num = atol(s.c_str() + k);
        }
        if (num >= 0 && nl > 0 && num == prev + 1) { seg += '\n'; seg.append(s, body, e - body); ++nl; prev = num; }
        else {
            flush();
            if (num >= 0) { seg.append(s, body, e - body); nl = 1; prev = num; }
        }
        if (on >= 2) {
            const char c = i < e ? s[i] : ' ';
            if (num < 0 && e - i >= 4 && s.compare(i, 4, "@@ -") == 0) { dflush(); hunk = true; }
            else if (hunk) {
                const bool head = c == '-' && e - i >= 4 && s.compare(i, 4, "--- ") == 0 && s.compare(e, 5, "\n+++ ") == 0;   // the next file
                if (num < 0 && !head && (c == ' ' || c == '+' || c == '-')) {
                    const size_t b = std::min(i + 1, e);
                    if (c != '-') { if (!dn.empty()) dn += '\n'; dn.append(s, b, e - b); }
                    if (c != '+') { if (!dold.empty()) dold += '\n'; dold.append(s, b, e - b); }
                    del |= c == '-'; ++dl;
                } else if (c != '\\') dflush();
            }
            if (!hunk) {
                std::string path;
                const long g = num >= 0 ? -1 : grep(i, e, path, body);
                if (g >= 0 && (gl == 0 || path != gp || g > gn)) {
                    if (gl > 0 && path == gp && g == gn + 1) gs.back() += '\n'; else gs.emplace_back();
                    gs.back().append(s, body, e - body);
                    gp = path; gn = g; ++gl;
                } else if (g >= 0) { gflush(); gs.emplace_back(s, body, e - body); gp = path; gn = g; gl = 1; }
                else if (!(gl > 0 && e - i == 2 && s.compare(i, 2, "--") == 0)) gflush();
            }
        }
        i = e + 1;
    }
    flush(); gflush(); dflush();
    return alt;
}

// One request: the HTTP thread that made it waits here and streams its text; the engine thread fills it in.
struct Job {
    std::unique_ptr<Sampler> resume_sampler;
    std::vector<int32_t> T;
    LookupIndex alt;                // the prompt's numbered lines without their numbers (lookup_strip), for LookupCtl
    const std::chrono::steady_clock::time_point t_in = std::chrono::steady_clock::now();
    GenReq r;
    bool gone() const { return r.gone && r.gone->load(std::memory_order_relaxed); }
    std::mutex mu;
    std::condition_variable cv;
    std::string text;               // text so far that is safe to show (no half stop string or UTF-8 character)
    bool fin = false, fresh = false;
    std::atomic<bool> cancel{false};
    GenOut out;
    std::string err;
    // G9_THINK_ROOM: the reply so far, and what the first part measured once the thinking was closed and the job continued
    std::vector<int32_t> ids;
    int think_budget = 0, n_think = 0, gen0 = 0, n_prompt0 = 0, n_reused0 = 0;
    bool in_think = false, wrap = false;
    double t_prompt0 = 0, t_gen0 = 0;
};

// Where a step of the engine thread that took too long spent its time (G9_SLOW_MS, default 250; 0: off). One log line:
// the n-gram table on the host, major page faults (pages read from the disk or swap), and the time tasks of this machine
// stood still for the disk or for memory (/proc/pressure). What is left is the GPU or this process's own work.
struct SlowWatch {
    using clk = std::chrono::steady_clock;
    static double lim() { static const double v = getenv("G9_SLOW_MS") ? atof(getenv("G9_SLOW_MS")) : 250; return v; }
    static double pressure(const char * f) {   // "some" total, ms
        double us = 0;
        if (FILE * p = fopen(f, "r")) { char l[256]; if (fgets(l, sizeof l, p)) if (const char * t = strstr(l, "total=")) us = atof(t + 6); fclose(p); }
        return us * 1e-3;
    }
    static double evicted() {   // ms the driver kept GPU queues stopped, every process of this machine
        double ms = 0;
        glob_t g{};
        if (glob("/sys/class/kfd/kfd/proc/*/stats_*/evicted_ms", 0, nullptr, &g) == 0)
            for (size_t i = 0; i < g.gl_pathc; ++i) if (FILE * p = fopen(g.gl_pathv[i], "r")) { double v = 0; if (fscanf(p, "%lf", &v) == 1) ms += v; fclose(p); }
        globfree(&g);
        return ms;
    }
    struct Snap { double tab = 0, io = 0, mem = 0, ev = 0; long flt = 0, me = 0; } a;
    clk::time_point t0 = clk::now();
    static Snap snap() {
        Snap s; s.tab = Qwen35::table_ms();
        rusage u{}; getrusage(RUSAGE_SELF, &u); s.flt = u.ru_majflt; getrusage(RUSAGE_THREAD, &u); s.me = u.ru_majflt;
        s.io = pressure("/proc/pressure/io"); s.mem = pressure("/proc/pressure/memory"); s.ev = evicted();
        return s;
    }
    Snap last = a;
    clk::time_point tl{};
    // before a step: the figures are read at most once a second (a slow step's own share is what grew since)
    void begin() { if (lim() <= 0) return; t0 = clk::now(); if (t0 - tl > std::chrono::seconds(1)) { last = snap(); tl = t0; } a.tab = Qwen35::table_ms(); }
    template <class F> void end(F what) {
        if (lim() <= 0) return;
        const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        if (ms < lim()) return;
        const Snap b = snap();
        fprintf(stderr, "g9-server: slow step: %s, %.0f ms (n-gram table %.0f ms; major faults %ld, %ld in this thread; GPU queues stopped by the driver %.0f ms, all programs; machine waiting for disk %.0f ms, "
                "for memory %.0f ms in the last %.1f s)\n", std::string(what()).c_str(), ms, b.tab - a.tab, b.flt - last.flt, b.me - last.me, b.ev - last.ev, b.io - last.io, b.mem - last.mem,
                std::chrono::duration<double>(clk::now() - tl).count());
        last = b; tl = clk::now();
    }
};

// What the HTTP handlers use: the Qwen engine (slots, MTP, images) or the Inkling one.
struct GenEngine {
    virtual ~GenEngine() = default;
    std::unique_ptr<Text> tx;
    virtual int n_slots() const = 0;
    virtual int n_embd() const = 0;
    virtual bool kv_host() const { return false; }
    virtual json slots_json(int id_offset = 0) const { (void) id_offset; return json::array(); }
    virtual json replicas_json() const { return json::array(); }   // --cards with groups of cards: which cards each replica has
    // run one request: on_text(text so far, final) as text arrives (in the calling thread); it returns false to cancel
    virtual GenOut generate(const std::vector<int32_t> & T, const GenReq & r, const std::function<bool(const std::string &, bool)> & on_text) = 0;
};

// The model and its slots. One engine thread owns the GPU and runs a scheduler loop:
// - a new request takes the idle slot whose tokens share the longest prefix with its prompt (else the least recently
//   used one), restores that slot's longest checkpoint if the state went past the shared prefix, and prefills the rest
//   while the prefill runs, the other slots keep decoding: between its chunks and between a chunk's layers
//   (Qwen35::yield_fn) they get G9_DECODE_SHARE (0.5) of the GPU time. The chunks themselves stay as they are, so the
//   prompt's state is the same as without the others. A waiting request with less left to read than the running prefill
//   is read first, from that prefill's next chunk boundary;
// - every round, each active slot runs one MTP cycle in turn, or all decode one token together (decode_batch, at most
//   --batch-max columns a call), whichever gave more tokens a second lately (both are timed; the other way is tried again
//   for 4 rounds in 256). A slot alone always uses MTP. Every way gives decode()'s logits bit for bit and the sampler
//   draws once a token, so a request's text does not depend on what the other slots do;
// - tokens decoded plainly leave (hidden row, token) pairs the MTP head has not seen: they are kept (Slot::hb, pt) and fed
//   to it before the slot's next MTP cycle or its next turn.
// G9_SLOT_SCHED=0: the old way (a prefill holds every slot; MTP only for a request that never shared a step).
// --draft-vocab N (or G9_MTP_VOCAB, or the head file's ruby.mtp.draft_vocab): the MTP draft lm_head scores only ids
// 0 .. N - 1 (BPE merge order: the common ones); the verify scores the full vocabulary, so the output is the same, only the
// acceptance changes. 0: the full vocabulary. --mtp-gap G (or G9_MTP_GAP, or ruby.mtp.gap): adaptive depth for greedy MTP.
// main() sets both from mtp_settings() (mtp_head.h).
static int draft_vocab = 0;
static bool spec_on = true;   // MtpSettings::spec: off when the depth is a head file's
static float mtp_gap = 0;
static bool joint_on = false;  // the gap is a Qwen4 head file's: DraftStop in its place (spec_ctl.h)
// --dflash FILE (or G9_DFLASH), default off: a DFlash2 drafter GGUF for Qwen4-35B-A3B on one card (or --cards): up to 7 drafts
// a pass beside the MTP head's; the verify is the same, so the text is too. Needs --mtp on.
static std::string dflash_path;
// --edit-checkpoint (or G9_EDIT_CHECKPOINT=1), default off: a prompt's prefill also keeps a checkpoint 128 .. 255 tokens before
// its end (CheckpointStore::prefill), so an edit to the last message re-prefills only the tail. It adds a prefill boundary,
// which changes Qwen4's greedy output against an unsplit prefill; off, the prefill boundaries are the release's.
static bool edit_checkpoint = false;
// --sys-checkpoint (or G9_SYS_CHECKPOINT=1), default off: a prompt's prefill also keeps a checkpoint where the system prompt
// and tools end (GenReq::sys_end), so a new conversation that shares them restores there and reads only its own messages.
// Like --edit-checkpoint it adds a prefill boundary (Qwen4's greedy text can differ from an unsplit prefill); every request
// with those system prompt and tools splits at the same place, restored or not, so restored and cold replies agree.
static bool sys_checkpoint = false;
// --chat-resume MB (or G9_CHAT_RESUME_MB), default 0 (off): pinned host RAM for conversations that slots let go
// (ConvArchive), so returning to an earlier chat restores its KV rows and recurrent state on any slot instead of reading
// its prompt again. G9_CHAT_RESUME_MIN (default 512): a conversation is kept only when its checkpoint holds at least this
// many tokens past what the new request shares with it.
static size_t chat_resume_mb = 0;
// G9_CKPT_HOST_MB (default 4096): pinned host RAM for one engine's recurrent-state checkpoints (each card's with --cards),
// shared out over its slots. 2.1.2: 4 GiB fixed, on top of any host KV and chat resume.
static size_t ckpt_host_bytes() {
    static const size_t b = (size_t) (getenv("G9_CKPT_HOST_MB") ? std::max(0, atoi(getenv("G9_CKPT_HOST_MB"))) : 4096) << 20;
    return b;
}
// G9_CKPT_DROP_PAST (default 1): before a prompt is read, a slot drops its checkpoints longer than the prefix it keeps (as
// --edit-checkpoint's prefill always did). The KV rows past that prefix are rewritten, so those checkpoints can never be
// restored correctly again: a chat that lost its slot left them holding the host budget until they were the oldest, pushing
// out checkpoints that could still be used, and one with the same token ids came back with stale bytes. 0: kept (2.1.2).
static bool ckpt_drop_past() { static const bool on = !getenv("G9_CKPT_DROP_PAST") || atoi(getenv("G9_CKPT_DROP_PAST")) != 0; return on; }
// G9_INK_GONE (default 1): Inkling (one slot and --slots) checks between prompt chunks whether the client has left; then it
// stops reading, keeps what it read (text prompts: the state and a checkpoint there, so a retry goes on from it) and ends the
// request as cancelled. 0: the prompt is read to its end (2.1.2).
static bool ink_gone() { static const bool on = !getenv("G9_INK_GONE") || atoi(getenv("G9_INK_GONE")) != 0; return on; }
struct ReadGone : std::runtime_error { ReadGone() : std::runtime_error("client gone") {} };
// G9_PEN_MTP (default 1): a Qwen request with a repeat, presence or frequency penalty keeps its MTP and lookup drafts. The sampler draws
// from row after row of the verify, each draft it keeps in the penalties' window before the next draw, as plain decode does, so the
// text is plain decode's. It works on a row's largest logits and (penalties that raise some) those of the window's tokens
// (Sampler::sample_top, Qwen35::gather_rows), and on the whole row where they do not settle the token. 0: such a request decodes
// plainly, a whole row a token (2.1.2).
static bool pen_mtp() { static const bool on = !getenv("G9_PEN_MTP") || atoi(getenv("G9_PEN_MTP")) != 0; return on; }
static size_t vision_vram = 0;   // --mmproj: what the vision model will take of the card, loaded after the engine
static int chat_resume_min = 512;
// --base-cache MB (or G9_BASE_CACHE_MB): keeps system prompts and tools apart from the chats, in host RAM and on the disk
// (BaseCache). Turns --sys-checkpoint on.
static size_t base_mb = 0, base_card_mb = 0, base_disk_mb = 8192;
static int base_card_idle = 600, base_ram_idle = 0, base_min = 1024;
static std::string base_dir, base_key;
static bool base_per_card = false;
static std::unique_ptr<BaseCache> make_base_cache(const char * who, size_t state, int dev, bool several) {
    BaseCache::Options o;
    o.ram = base_mb << 20; o.card = several ? 0 : base_card_mb << 20; o.disk = base_disk_mb << 20;
    if (several && base_card_mb > 0) fprintf(stderr, "g9-server: %s: --base-card: one card only, not used\n", who);
    o.card_idle = base_card_idle; o.ram_idle = base_ram_idle;
    o.device = dev; o.dir = base_dir; o.key = base_key;
    if (!o.dir.empty() && base_per_card) { (void) ::mkdir(o.dir.c_str(), 0700); o.dir += "/card" + std::to_string(dev); }
    std::unique_ptr<BaseCache> b;
    try { b = std::make_unique<BaseCache>(o, state); }
    catch (const std::runtime_error & e) {
        fprintf(stderr, "g9-server: %s: %s: kept in RAM only\n", who, e.what());
        o.dir.clear();
        b = std::make_unique<BaseCache>(o, state);
    }
    fprintf(stderr, "g9-server: %s: base prompts: up to %zu MB of host RAM, %zu MB of the card%s; %zu found on the disk\n", who, base_mb, o.card >> 20,
            o.dir.empty() ? "" : ", and the disk", b->stats().on_disk);
    return b;
}
template <class Rows> static void keep_base_prompt(BaseCache & base, const char * who, const CheckpointStore & ck, const std::vector<int32_t> & T, int n, Rows && rows, hipStream_t st) {
    if (n < std::max(1, base_min) || n >= (int) T.size() || std::any_of(T.begin(), T.begin() + n, [](int32_t t) { return t < 0; })) return;
    if (base.touch(T, (size_t) n)) return;
    const void * state = nullptr;
    bool host = false;
    ck.each_prefix_of(T, (size_t) n - 1, (size_t) n, [&](size_t, const void * p, bool h) { state = p; host = h; });
    if (!state) return;
    const auto ta = clk::now();
    const bool ok = base.put(T, (size_t) n, rows(n), state, host, st);
    const auto t = base.stats();
    fprintf(stderr, "g9-server: %s: base prompt: %s %d tokens in %.1f ms; %zu kept, %.0f MB in RAM, %.0f MB on the card\n", who, ok ? "kept" : "no room for", n,
            std::chrono::duration<double, std::milli>(clk::now() - ta).count(), t.entries, t.ram / 1048576.0, t.card / 1048576.0);
}
static const char * base_from(BaseCache::From f) {
    return f == BaseCache::From::card ? "the card, a base prompt" : f == BaseCache::From::ram ? "host RAM, a base prompt" : "the disk, a base prompt";
}

// Live per-slot telemetry for GET /slots (llama-server compatible, lock-free and per-Engine so --cards does not collide).
struct LiveSlot {
    std::atomic<bool> processing{false}, speculative{false};
    std::atomic<int> id_task{0}, n_ctx{0}, n_prompt_tokens{0}, n_prompt_cache{0}, n_prompt_processed{0}, n_decoded{0}, max_tokens{0};
};
static std::atomic<int> g_live_seq_{0};

// G9_SPEC_TRACE=FILE: for tuning the draft rules off the GPU. A request: "T" and its prompt, "A" and its lookup_strip tokens;
// a cycle: "C n_past lookup_drafts bucket drafts draft_ms cycle_ms accepted", each head draft's lead, "|", the tokens emitted
static FILE * spec_trace() {
    static FILE * const f = getenv("G9_SPEC_TRACE") ? fopen(getenv("G9_SPEC_TRACE"), "a") : nullptr;
    return f;
}

// live prompt-read gauges for /metrics (ruby_prefill_*), a state a slot: g9-server-gauge.h
// Engine adds its replica's first slot itself (pf_off_). Muse Glimmer's engines count from 0: behind the router, theirs is that of the card
// the reading thread runs on, the replica's home card (set_base, at load).
struct PrefillGauge : g9gauge::Prefill {
    void set_base(int dev, int base) { if (dev >= 0 && dev < N) { base_[dev] = base; any_ = true; } }
    void begin(int slot, int left, int from) { Prefill::begin(at(slot), left, from); }
    void mark(int slot, int n_past) { Prefill::mark(at(slot), n_past); }
    void end(int slot) { Prefill::end(at(slot)); }
private:
    static constexpr int N = 64;
    int at(int slot) const {
        int d = -1;
        return any_ && slot >= 0 && hipGetDevice(&d) == hipSuccess && d >= 0 && d < N ? slot + base_[d] : slot;
    }
    int base_[N] = {};
    bool any_ = false;
};
static PrefillGauge g_pf;

// GET /metrics (Prometheus text). llama.cpp's metric names where one exists, so dashboards made for llama-server
// work; ruby_* otherwise. Token and time counters grow when a request finishes; Wave 26 speculation / paged-KV
// counters are atomic so every engine updates them lock-free.
struct Metrics {
    std::mutex mu;
    uint64_t req_ok = 0, req_err = 0, n_prompt = 0, n_reused = 0, n_gen = 0;
    double t_prompt = 0, t_gen = 0;
    std::atomic<int> inflight{0};
    std::atomic<uint64_t> grammar_jump_tokens{0};
    std::atomic<uint64_t> grammar_filter_trimmed{0};
    std::atomic<uint64_t> tree_verify_cycles{0};
    std::atomic<uint64_t> tree_alt_recoveries{0};
    std::atomic<uint64_t> paged_kv_prefix_tokens{0};
};
static Metrics g_met;

static inline void g9_met_record_grammar(const g9_grammar_stats & before, const g9_grammar_stats & after) {
    if (after.jump_tokens > before.jump_tokens)
        g_met.grammar_jump_tokens.fetch_add((uint64_t) (after.jump_tokens - before.jump_tokens), std::memory_order_relaxed);
    if (after.filter_trimmed > before.filter_trimmed)
        g_met.grammar_filter_trimmed.fetch_add((uint64_t) (after.filter_trimmed - before.filter_trimmed), std::memory_order_relaxed);
}

// Compact a Q4TreeSpec by removing grammar-disallowed subtrees (preserving DFS preorder).
static inline int g9_q4_tree_filter_grammar(const Sampler & smp, Q4TreeSpec & tree, g9_grammar_stats & gstats) {
    if (!tree.valid() || tree.n <= 1 || !smp.constrained()) return 0;
    bool keep[Q4TreeSpec::MAX_NODES] = {};
    const g9_grammar_stats gs0 = gstats;
    const int trimmed = g9_grammar_filter_tree_mask(smp, tree.n, tree.tokens, tree.parent, keep, &gstats);
    g9_met_record_grammar(gs0, gstats);
    if (trimmed <= 0) return 0;
    Q4TreeSpec next;
    next.init_root(tree.tokens[0]);
    int remap[Q4TreeSpec::MAX_NODES];
    std::fill(remap, remap + Q4TreeSpec::MAX_NODES, -1);
    remap[0] = 0;
    for (int i = 1; i < tree.n; ++i) {
        if (!keep[i]) continue;
        const int p = remap[tree.parent[i]];
        if (p < 0) continue;
        remap[i] = next.add_node(tree.tokens[i], p);
    }
    if (next.finalize()) tree = next;
    return trimmed;
}

// Optional process-wide whole-repo zero-VRAM n-gram / suffix-automaton index (G9_REPO_INDEX=<dir>).
// Built once per engine startup using the model's own tokenizer, frozen for lock-free reads, and attached
// to every NgramStack as the final fallback behind LookupTrail / NgramModPool / NgramMapK4v.
static std::shared_ptr<RepoNgramIndex> g9_build_repo_index(const Text & tx) {
    const std::string dir = RepoNgramIndex::env_dir();
    if (dir.empty()) return nullptr;
    auto idx = std::make_shared<RepoNgramIndex>(RepoNgramIndex::Config::from_env());
    const auto t0 = std::chrono::steady_clock::now();
    const size_t nfiles = idx->index_directory(dir, [&](const std::string & content, std::vector<int32_t> & out) {
        out = tx.tokenize(content, false, false);
    });
    idx->freeze();
    const auto st = idx->stats();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "g9-server: G9_REPO_INDEX=%s indexed %zu files (%zu tokens, %.1f MiB host RAM) in %.0f ms\n",
            dir.c_str(), nfiles, st.tokens_indexed, st.memory_bytes / (1024.0 * 1024.0), ms);
    return idx;
}

class Engine : public GenEngine {
public:
    bool kv_host() const override { return m_->kv_host(); }
    void set_slot_base(int b) { pf_off_ = b; }   // --cards: the slot ids of this card's gauges start at b
    Engine(const std::string & path, int n_ctx, int mtp_d, const std::string & mtp_file, bool kv_q8, int n_slots, int bmax, int dev = 0)
        : mtp_d_(mtp_d), n_ctx_(n_ctx), bmax_(std::max(1, std::min(bmax, (int) Qwen35::BMAX))) {
        tx = std::make_unique<Text>(path);
        G9_CK(hipSetDevice(dev));   // the llama backend init leaves another card current when several are visible
        f_.open(path);
        mc_ = load_config(f_);
        if (mc_.arch != Arch::QWEN35) throw std::runtime_error("g9-server: only qwen35 so far");
        if (n_slots < 1) n_slots = 1;
        QwenOptions o; o.n_ctx = n_ctx; o.load_mtp = mtp_d > 0; o.mtp_path = mtp_file; o.kv_q8 = kv_q8; o.n_slots = n_slots; o.dflash_path = dflash_path;
        m_ = std::make_unique<Qwen35>(f_, mc_.qwen, o);
        if (mtp_d_ > 0 && !m_->has_mtp()) { fprintf(stderr, "g9-server: no MTP head: --mtp off\n"); mtp_d_ = 0; }
        if (draft_vocab > 0) m_->mtp_vocab = draft_vocab;   // the draft lm_head scores only ids 0 .. N - 1 (the verify is exact)
        if (mc_.qwen.qwen4 && q4_tree_env_.enabled) {
            fprintf(stderr, "g9-server: Qwen4 token-tree speculation enabled (G9_Q4_TREE=1, W=%d, K=%d%s)\n",
                    q4_tree_env_.width > 0 ? q4_tree_env_.width : 12, q4_tree_env_.branch_k,
                    q4_hybrid_tree_ ? ", G9_Q4_HYBRID_TREE=1" : "");
        }
        S_.resize(n_slots);
        if (copies() && mtp_d_ > 0) {   // what one slot read or wrote, all draft from
            const auto pools = std::make_shared<NgramPools>();
            repo_idx_ = g9_build_repo_index(*tx);
            for (auto & S : S_) {
                S.stack.share(pools);
                if (repo_idx_) S.stack.set_repo_index(repo_idx_.get());
            }
        }
        live_ = std::make_unique<LiveSlot[]>(n_slots);
        for (int s = 0; s < n_slots; ++s) {
            live_[s].n_ctx.store(n_ctx, std::memory_order_relaxed);
            live_[s].speculative.store(mtp_d_ > 0, std::memory_order_relaxed);
            live_[s].processing.store(false, std::memory_order_relaxed);
            live_[s].n_prompt_cache.store(0, std::memory_order_relaxed);
        }
        const int nv = ckpt_vram_per_slot(n_slots);   // checkpoints a slot keeps in VRAM (~160 MB each); the rest go to host RAM
        for (int s = 0; s < n_slots; ++s) {        // each slot's state buffers keep their addresses, so a store per slot
            m_->use_slot(s);
            S_[s].ck = std::make_unique<CheckpointStore>(m_->state_regions(), nv, ckpt_host_bytes() / n_slots);
        }
        m_->use_slot(0);
        if (chat_resume_mb > 0 || base_mb > 0) {   // the KV rows must be plain prefixes on one card, the state copied on the model's stream
            bool one_card = !m_->seq_regions(1).empty();
            for (auto & r : m_->state_regions()) one_card = one_card && !r.s;
            if (one_card && base_mb > 0 && !m_->split()) base_ = make_base_cache("base cache", S_[0].ck->bytes_per_checkpoint(), dev, false);
            else if (base_mb > 0) fprintf(stderr, "g9-server: --base-cache off: Qwen with host KV or on two cards\n");
            if (chat_resume_mb == 0) {}
            else if (one_card) {
                arch_ = std::make_unique<ConvArchive>(chat_resume_mb << 20, S_[0].ck->bytes_per_checkpoint());
                fprintf(stderr, "g9-server: chat resume: up to %zu MB of host RAM for conversations slots let go (%.0f MB state a checkpoint)\n",
                        chat_resume_mb, S_[0].ck->bytes_per_checkpoint() / 1048576.0);
            } else fprintf(stderr, "g9-server: chat resume off: host KV or a split (the KV rows are not one card's)\n");
        }
        warmup();
        for (int h : {0, 1}) { pl_ms_[h].assign(n_slots + 1, 0); pl_n_[h].assign(n_slots + 1, 0); pr_ms_[h].assign(n_slots + 1, 0); pr_tok_[h].assign(n_slots + 1, 0); pr_n_[h].assign(n_slots + 1, 0); }
        if (mtp_d_ > 0) for (auto & S : S_) S.hb.alloc((size_t) HBC * m_->h_width() * 4);
        // while a prompt is read: is its client still there (between two chunks, and between two layers on one card), and with
        // several slots the steps of the other chats
        const bool share = sched_ && n_slots > 1;
        m_->yield_fn = [this, share](bool in_chunk) { if (in_chunk) gone_mid(m_->slot()); else gone_edge(m_->slot(), *m_); if (share) breathe(in_chunk); };
        m_->yield_want = [this, share] { gone_mid(m_->slot()); return share && !decoding().empty(); };
        m_->chunk_done = [this] { mark_read(m_->slot(), m_->n_past()); g_pf.mark(pf_off_ + m_->slot(), m_->n_past()); };
        // a row / tensor split (no yield_fn there; G9_SPLIT_CANCEL): the same check at a chunk's start, every card stops there
        m_->split_stop = [this] { const int s = m_->slot(); return s >= 0 && S_[s].job && S_[s].job->gone(); };
        m_->split_edge = [this] { gone_edge(m_->slot(), *m_); };
        open_reader(o);
        G9_CK(hipGetDevice(&dev_));   // the model's card (a layer split: the home card)
        th_ = std::thread([this] { G9_CK(hipSetDevice(dev_)); loop(); });   // HIP's current card is per thread
    }
    // G9_WARMUP (default 1): at load, a dummy prefill on slot 0 down both of start()'s paths (GEMM prefill of a long
    // prompt, forward_n chunks + the MTP pairs of a short one), then reset. The first prefill in a process pays one-time
    // costs (kernel code objects loaded on first launch, some per prefill length; library and buffer first use). Measured
    // (same binary, G9_WARMUP 0 / 1, 4 fresh requests of 64-160 tokens + 128 generated): Qwen4-35B-A3B request 1 2.27 ->
    // 1.17 s (mtp 1: 2.40 -> 0.97 s; later requests 0.9-1.1 s), Qwen3.8-27B IQ3_XXS 5.33 -> 4.03 s (later 3.9 s); decode
    // tok/s and the greedy text unchanged; the warm-up adds 1.2-1.5 s (Qwen4) / 2.1 s (Qwen3.8) to the load. Without it a
    // client timing the whole first reply saw ~50 tok/s.
    void warmup() {
        if (getenv("G9_WARMUP") && atoi(getenv("G9_WARMUP")) == 0) return;
        const auto t0 = clk::now();
        Qwen35 & m = *m_;
        const hipStream_t st = m.stream();
        const int NM = Qwen35::NMAX;
        std::vector<int32_t> w(160);   // the GEMM prefill: a typical first prompt (its kernels depend on the length)
        for (size_t i = 0; i < w.size(); ++i) w[i] = 1000 + (int32_t) (i * 7 % 997);
        m.reset();
        if (m.pchunk() > 0) { m.prefill(w.data(), (int) w.size(), mtp_d_ > 0); m.reset(); }
        for (int a = 0; a < 2 * NM; a += NM) {   // forward_n, as feed_text without the GEMM prefill
            m.forward_n(&w[a], NM);
            m.commit(NM);
            if (mtp_d_ > 0) {
                const int HW = m.h_width();
                G9_CK(hipMemcpyAsync(m.hcat(), m.hpend(), HW * 4, hipMemcpyDeviceToDevice, st));
                G9_CK(hipMemcpyAsync(m.hcat() + HW, m.h_n(0), (size_t) (NM - 1) * HW * 4, hipMemcpyDeviceToDevice, st));
                G9_CK(hipMemcpyAsync(m.hpend(), m.h_n(NM - 1), HW * 4, hipMemcpyDeviceToDevice, st));
                m.mtp(m.hcat(), &w[a], NM, a, false);
            }
        }
        S_[0].ck->save(std::vector<int32_t>(w.begin(), w.begin() + 2 * NM), st);   // start(): the checkpoint
        m.forward_n(&w[2 * NM], 1);                                                // the prompt's last token
        m.commit(1);
        {   // the first token: pick (greedy) and the sampled draw's top-K
            int32_t y; float v;
            m.topk_rows(m.logits_n(0), 0, 1, 1, &y, &v);
            std::vector<int32_t> ki(64); std::vector<float> kv(64);
            m.topk_rows(m.logits_n(0), 0, 1, 64, ki.data(), kv.data());
        }
        m.decode(w[2 * NM + 1]);                                                   // a plain decode step
        G9_CK(hipStreamSynchronize(st));
        S_[0].ck->clear();
        m.reset();
        fprintf(stderr, "g9-server: warm-up prefill %.2f s (G9_WARMUP=0 skips)\n", std::chrono::duration<double>(clk::now() - t0).count());
    }
    ~Engine() {
        { std::lock_guard<std::mutex> lk(qm_); stop_ = true; }
        qcv_.notify_all();
        if (th_.joinable()) th_.join();
        if (rth_.joinable()) {
            { std::lock_guard<std::mutex> lk(rmu_); rstop_ = true; }
            rcv_.notify_all();
            rth_.join();
            if (rd_slot_ >= 0) m_->take_back(rd_slot_, *rd_);
        }
    }
    int n_slots() const override { return (int) S_.size(); }
    int n_embd() const override { return mc_.qwen.n_embd; }

    GenOut generate(const std::vector<int32_t> & T, const GenReq & r, const std::function<bool(const std::string &, bool)> & on_text) override {
        if (T.empty()) throw std::runtime_error("empty prompt");
        if ((int) T.size() + 8 > n_ctx_) throw std::runtime_error("prompt longer than the context (" + std::to_string(n_ctx_) + ")");
        for (auto & im : r.imgs) if (im.seq) throw std::runtime_error("internal: sequential image rows on the M-RoPE engine");
        auto j = std::make_shared<Job>();
        j->T = T; j->r = r;
        static const bool lk_on = !getenv("G9_LOOKUP") || atoi(getenv("G9_LOOKUP")) != 0;
        static const bool lk_strip_on = !getenv("G9_LOOKUP_STRIP") || atoi(getenv("G9_LOOKUP_STRIP")) != 0;
        if (mtp_d_ > 0 && lk_on && lk_strip_on && (mc_.qwen.qwen4 || !mc_.qwen.moe)) {   // in this thread, before the queue: the engine never waits for it
            const auto ta = clk::now();
            j->alt.extend(lookup_strip(*tx, T));
            if (getenv("G9_LOOKUP_LOG"))
                fprintf(stderr, "g9-server: lookup: %zu tokens of numbered lines without their numbers (%.1f ms)\n", j->alt.tok.size(),
                        std::chrono::duration<double, std::milli>(clk::now() - ta).count());
        }
        { std::lock_guard<std::mutex> lk(qm_); q_.push_back(j); }
        qcv_.notify_one();
        for (;;) {
            std::string t;
            bool fin;
            {
                std::unique_lock<std::mutex> lk(j->mu);
                j->cv.wait(lk, [&] { return j->fresh || j->fin; });
                t = j->text; fin = j->fin; j->fresh = false;
            }
            if (fin) break;
            if (!j->cancel && !on_text(t, false)) j->cancel = true;
        }
        if (!j->err.empty()) throw std::runtime_error(j->err);
        on_text(j->out.text, true);
        return j->out;
    }

private:
    struct Slot {
        std::vector<int32_t> cur;                 // the tokens the slot's state holds (its n_past)
        std::unique_ptr<CheckpointStore> ck;
        std::shared_ptr<Job> job;                 // the request it runs, or none
        uint64_t used = 0;                        // last use (least recently used goes first)
        // the request's decoding state
        int mode = 0;                             // 0 plain sampling, 1 greedy MTP, 2 sampled MTP
        bool ready = false, reading = false;      // prompt read: decoding; its prefill is running
        size_t need = 0; int skips = 0;           // tokens left to read (estimate); times another prefill went first
        size_t over = 0;                          // tokens read ahead of this prompt since its reading began (read_order.h)
        bool dirty = false;                       // a read did not finish: the state is past cur, so the next read rewinds
        size_t kept = 0;                          // G9_READ_KEEP: the prefix a read stopped by its client kept (a checkpoint), 0: none
        bool bl_ok = false;                       // ph / pt complete: MTP can go on
        DevBuf hb;                                // HBC rows: the h of pt's pairs once the model's buffer is reused
        bool in_model = false;                    // ph points into the model's h_n rows (until another call)
        double mt_ms[2] = {0, 0}, mt_tok[2] = {0, 0}; int mt_n[2] = {0, 0};   // MTP cycles (alone, beside the reader): running mean time and tokens, cycles timed
        size_t mtp_n = 0;                         // leading tokens of cur whose MTP state (MTP KV, pending h) is current
        size_t prompt_n = 0;                      // the length of the prompt the slot read last (cur past it: its reply)
        bool done = false;
        int32_t y = -1;                           // the last token emitted, not yet fed
        const float * ph = nullptr;               // MTP: the hidden state the next draft starts from
        std::vector<int32_t> pt;                  // MTP: tokens since ph (pair i: row i of ph, pt[i]); the last is y
        DraftSwitch sw; bool in_sw = false, dfl_now = false;   // which drafter, per cycle; settle: the drafts are DFlash2's
        DflCtl dc;                                // DFlash2: drafts to verify
        bool keep_pairs = false;                  // settle: append the cycle's pairs to hb
        bool lk_run = false;                      // the last cycle took a long lookup's drafts, all of them
        DraftStop stop;                           // a head file's: how far to draft
        SpecCtl ctl;                              // MTP: depth and lookup drafts (spec_ctl.h)
        LookupIndex ix;                           // cur's tokens, for the long lookups
        NgramStack stack;                         // Qwen4: the copy this reply is making, then what earlier replies held; dense: the latter
        bool learn = false;                       // stack follows cur
        bool pooled = false;                      // dense models: the last lookup's tokens are from the tables, not from the text
        CopyCtl::Reply copy[2];                   // dense models: this reply's copied stretches, [1] those from the tables (they break more often)
        std::unique_ptr<Sampler> smp;
        g9_grammar_stats gstats;
        int max_new = 0;
        size_t maxstop = 0;
        clk::time_point t1;
    };

    void publish(Job & j, const std::string & t, bool fin) {
        { std::lock_guard<std::mutex> lk(j.mu); if (fin) j.fin = true; else { j.text = t; j.fresh = true; } }
        j.cv.notify_one();
    }

    // emit token t for slot S; false: the request is done. row: the logits t was picked from (device), for logprobs
    bool emit(Slot & S, int32_t t, const float * row = nullptr) {
        Job & j = *S.job;
        GenOut & out = j.out;
        if (S.done) return false;
        if (j.cancel || j.gone()) { j.cancel = true; out.finish = "cancelled"; S.done = true; return false; }
        if (tx->is_eog(t)) { out.finish = "stop"; S.done = true; return false; }
        if (row && j.r.logprobs >= 0) {   // only when the request asks: the row to the host, then its log-softmax
            std::vector<float> lg(m_->n_vocab());
            m_->row_to_host(row, lg.data());
            out.lps.push_back(token_logprob(lg.data(), (int) lg.size(), t, j.r.logprobs));
        }
        const size_t before_piece = out.text.size();
        out.text += tx->piece(t, std::binary_search(j.r.keep.begin(), j.r.keep.end(), t));
        ++out.n_gen;
        const int lsi = (int) (&S - S_.data());
        if (lsi >= 0 && lsi < (int) S_.size()) live_[lsi].n_decoded.store(out.n_gen, std::memory_order_relaxed);
        if (trim_new_stop(out.text, before_piece, j.r.stop, out.stop_word)) {
            out.finish = "stop"; S.done = true; return false;
        }
        if (out.n_gen >= S.max_new) { out.finish = "length"; S.done = true; }
        if (j.think_budget > 0) {
            j.ids.push_back(t);
            if (t == j.r.think_end) j.in_think = false;
            else if (t == j.r.think_start) j.in_think = true;
            else if (j.in_think) ++j.n_think;
            if (!S.done && j.in_think && j.n_think >= j.think_budget && utf8_ok(out.text) == out.text.size()) { j.wrap = true; S.done = true; }
        }
        // hold back a possible stop-string start and an unfinished UTF-8 character
        const size_t safe = utf8_ok(out.text.substr(0, out.text.size() - std::min(out.text.size(), S.maxstop ? S.maxstop - 1 : 0)));
        publish(j, out.text.substr(0, safe), false);
        return !S.done;
    }

    // the thinking reached its budget: the reply so far and a closing sentence with </think> join the prompt, and the job goes
    // back to the front of the queue; its slot holds all but the last token, so it answers at once. false: no room left
    bool wrap_think(int s) {
        Slot & S = S_[s];
        std::shared_ptr<Job> jp = S.job;
        Job & j = *jp;
        GenOut & o = j.out;
        j.wrap = false; j.think_budget = 0;
        std::vector<int32_t> w = tx->tokenize("\n\n" + j.r.think_msg + "\n", false, false);
        for (int32_t t : tx->tokenize("</think>\n\n", false, true)) w.push_back(t);
        if (S.max_new - o.n_gen - (int) w.size() < 1 || (int) (j.T.size() + j.ids.size() + w.size()) + 9 > n_ctx_) return false;
        fprintf(stderr, "g9-server: slot %d: thinking closed at %d tokens, %d left for the answer\n", s, j.n_think, S.max_new - o.n_gen - (int) w.size());
        j.n_prompt0 = o.n_prompt; j.n_reused0 = o.n_reused; j.t_prompt0 = o.t_prompt;
        j.t_gen0 = std::chrono::duration<double>(clk::now() - S.t1).count();
        for (int32_t t : w) o.text += tx->piece(t, std::binary_search(j.r.keep.begin(), j.r.keep.end(), t));
        o.n_gen += (int) w.size();
        j.gen0 = o.n_gen;
        for (int32_t t : w) S.smp->accept(t);
        j.resume_sampler = std::move(S.smp);
        S.job.reset();
        S.used = ++tick_;
        std::lock_guard<std::mutex> lk(qm_);
        j.T.insert(j.T.end(), j.ids.begin(), j.ids.end());
        j.T.insert(j.T.end(), w.begin(), w.end());
        q_.push_front(jp);
        return true;
    }

    void finish(int s) {
        Slot & S = S_[s];
        if (S.job->wrap) { if (wrap_think(s)) return; S.job->out.finish = "length"; }
        Job & j = *S.job;
        j.out.t_gen = j.t_gen0 + std::chrono::duration<double>(clk::now() - S.t1).count();
        const GenOut & o = j.out;
        const double wait = std::max(0.0, std::chrono::duration<double>(S.t1 - j.t_in).count() - o.t_prompt - j.t_gen0);
        fprintf(stderr, "g9-server: slot %d: waited %.2f s, read %.2f s, wrote %.2f s: prompt %d (%d reused), %d generated (%s), %.1f tok/s, %s%s",
                s, wait, o.t_prompt, o.t_gen, o.n_prompt, o.n_reused, o.n_gen, o.finish.c_str(), o.t_gen > 0 ? o.n_gen / o.t_gen : 0.0,
                S.mode == 0 ? "plain" : j.r.sp.temp <= 0.f ? "greedy" : "sampled", S.mode && !o.cycles ? " (MTP off: shared)" : "");
        if (o.cycles) fprintf(stderr, ", %d MTP cycles (%.2f drafts accepted a cycle)", o.cycles, (double) o.accepted / o.cycles);
        if (prof_ && pf_steps_) fprintf(stderr, "; engine since last: %d plain steps (mean width %.2f), decode %.1f ms, pick %.1f ms, emit %.1f ms a step",
                                        pf_steps_, (double) pf_cols_ / pf_steps_, pf_dec_ / pf_steps_, pf_pick_ / pf_steps_, pf_emit_ / pf_steps_);
        for (int r = 0; prof_ && r < 2; ++r) if (const MtpProf & p = pf_mtp_[r]; p.n)   // ms a cycle
            fprintf(stderr, "; %ld %s: %.1f columns, lookup %.3f, head %.2f, verify %.2f, accept + commit + emit %.2f ms", p.n,
                    r ? "lookup runs" : "MTP cycles", (double) p.cols / p.n, p.t[0] / p.n, p.t[1] / p.n, p.t[2] / p.n, p.t[3] / p.n);
        fprintf(stderr, "\n");
        S.gstats.log("g9-server");
        pf_steps_ = pf_cols_ = 0; pf_dec_ = pf_pick_ = pf_emit_ = 0;
        pf_mtp_[0] = pf_mtp_[1] = MtpProf();
        publish(j, "", true);
        if (s >= 0 && s < (int) S_.size()) {
            live_[s].n_prompt_cache.store((int) S.cur.size(), std::memory_order_relaxed);
            live_[s].processing.store(false, std::memory_order_release);
        }
        S.job.reset();
        S.smp.reset();
        S.used = ++tick_;
    }

    // the 64 best tokens of logits row `row` (device) that the tool-call grammar allows
    int allowed_row(Slot & S, const float * row, std::vector<int32_t> & ki, std::vector<float> & kv) {
        std::vector<float> lg(m_->n_vocab());
        m_->row_to_host(row, lg.data());
        ki.resize(64); kv.resize(64);
        return S.smp->topk_allowed(lg.data(), 64, ki.data(), kv.data());
    }
    // t if the grammar allows it, else the sampler's pick among the allowed tokens
    int32_t constrain(Slot & S, int32_t t, const float * row) {
        if (S.smp->allowed(t) || S.smp->release_if_cut(t)) return t;
        std::vector<float> lg(m_->n_vocab());
        m_->row_to_host(row, lg.data());
        return S.smp->sample_allowed(lg.data(), t);
    }
    // what slot S's sampler needs of n logits rows (device, n_vocab apart), for draw()
    struct Rows {
        const float * L = nullptr;
        int K = 0;                       // the largest logits of each row; 0: whole rows
        std::vector<int32_t> ki, xi;     // [n][K]; penalties that raise logits: the tokens they can raise
        std::vector<float> kv, lg;
        const float * xv = nullptr;      // [n][xi.size()], the model's buffer: until its next gather_rows
    };
    // next (nd): the drafts before the rows, which join the penalties' window as they are accepted
    Rows fetch(Slot & S, const float * L, int n, const int32_t * next, int nd) {
        Qwen35 & m = *m_;
        Rows R;
        R.L = L;
        R.K = pen_mtp() ? S.smp->topk_try(n) : S.smp->topk_needed();
        if (R.K && S.job->r.sp.penalties()) {
            if (!S.smp->pen_ids(next, nd, Qwen35::GATHER, R.xi)) R.K = 0;
            else if (!R.xi.empty() && !(R.xv = m.gather_rows(L, m.n_vocab(), n, R.xi.data(), (int) R.xi.size()))) R.K = 0;
        }
        if (R.K) {   // waits for the gathered ones too
            R.ki.resize((size_t) n * R.K); R.kv.resize((size_t) n * R.K);
            m.topk_rows(L, m.n_vocab(), n, R.K, R.ki.data(), R.kv.data());
        }
        return R;
    }
    // the sampler's own draw from row r, as plain decode makes it (not accepted yet)
    int32_t draw(Slot & S, Rows & R, int r) {
        const float * row = R.L + (size_t) r * m_->n_vocab();
        const size_t k = (size_t) r * R.K, nx = R.xi.size();
        int32_t t = -1;
        if (!R.K || !S.smp->sample_top(&R.ki[k], &R.kv[k], R.K, R.xi.data(), nx ? R.xv + r * nx : nullptr, (int) nx, t)) {
            R.lg.resize(m_->n_vocab());
            m_->row_to_host(row, R.lg.data());
            t = S.smp->sample(R.lg.data());
        }
        return constrain(S, t, row);
    }
    // the next token from logits row `row` (device) for a slot decoding plainly
    int32_t pick(Slot & S, const float * row) {
        Qwen35 & m = *m_;
        if (S.mode == 1) { int32_t y; float v; m.topk_rows(row, 0, 1, 1, &y, &v); y = constrain(S, y, row); S.smp->accept(y); return y; }   // greedy, as the MTP verify
        Rows R = fetch(S, row, 1, nullptr, 0);
        const int32_t t = draw(S, R, 0);
        S.smp->accept(t);
        return t;
    }

    // a request on slot s: prefix reuse / checkpoint, prefill, the first token
    void start(int s) { first(s, read(s, *m_)); }
    // the prefix reuse and the prefill on m (*m_, or the reader while the slot is lent to it); returns the logits row of the
    // last token, its stream idle
    const float * read(int s, Qwen35 & m) {
        const bool own_m = &m == m_.get();
        Slot & S = S_[s];
        Job & j = *S.job;
        GenOut & out = j.out;
        const std::vector<int32_t> & T = j.T;
        const int N = (int) T.size();
        out.n_prompt = N;
        gone_check(s);   // before anything of the slot changes
        S.kept = 0;
        S.max_new = j.gen0 + std::min(j.r.max_tokens - j.gen0, n_ctx_ - N - 8);
        if (j.gen0) out.n_prompt = j.n_prompt0;
        else if (j.r.think_room && j.r.think_end >= 0 && j.r.logprobs < 0) {
            // Reserve half of short replies for closing and answering. Leave tiny caps alone.
            j.think_budget = S.max_new >= 128 ? S.max_new - std::min(std::max(512, S.max_new / 4), S.max_new / 2) : 0;
            if (j.r.think_max > 0) j.think_budget = j.think_budget ? std::min(j.think_budget, j.r.think_max) : j.r.think_max;
            j.in_think = j.r.think_open; j.n_think = 0; j.ids.clear();
        }
        S.maxstop = 0;
        for (auto & x : j.r.stop) S.maxstop = std::max(S.maxstop, x.size());
        S.done = false;
        if (own_m) m.use_slot(s);
        const hipStream_t st = m.stream();
        const int E = mc_.qwen.n_embd, NM = Qwen35::NMAX;
        auto t0 = clk::now();
        if (own_m) stash();
        // ---- prefix reuse
        size_t L = 0;
        while (L < S.cur.size() && L < T.size() && S.cur[L] == T[L]) ++L;
        if (getenv("G9_REUSE_LOG") && L < S.cur.size() && L > 0) {   // debug: where a new prompt leaves the slot's tokens
            auto dump = [&](const char * nm, const std::vector<int32_t> & v) {
                fprintf(stderr, "g9-server: slot %d: reuse %s:", s, nm);
                for (size_t i = L >= 6 ? L - 6 : 0; i < std::min(v.size(), L + 10); ++i) {
                    std::string pc = v[i] >= 0 ? tx->piece(v[i], true) : std::string("<img>");
                    for (auto & ch : pc) if (ch == '\n') ch = '~';
                    fprintf(stderr, "%s%d:'%s'", i == L ? " || " : " | ", v[i], pc.c_str());
                }
                fprintf(stderr, "\n");
            };
            fprintf(stderr, "g9-server: slot %d: reuse: prompt %d, slot holds %zu (last prompt %zu), same for %zu\n", s, N, S.cur.size(), S.prompt_n, L);
            dump("slot", S.cur); dump("new ", T);
        }
        if (sched_ && S.bl_ok && !S.pt.empty() && m.n_past() == (int) S.cur.size() && ((L == S.cur.size() && L < (size_t) N) || arch_)) {
            feed_pairs(s, 1, &m);   // the MTP head catches up with the reply; the h of the last token fed waits in hpend
            G9_CK(hipMemcpyAsync(m.hpend(), S.ph, (size_t) m.h_width() * 4, hipMemcpyDeviceToDevice, st));
            S.mtp_n = S.cur.size();
        }
        S.bl_ok = false; S.in_model = false; S.pt.clear();
        // chat resume: the request leaves the slot's conversation, whose rows past L are about to be rewritten
        std::unique_lock<std::mutex> al(arch_mu_, std::defer_lock);   // the reader and the decoding side share the archive
        if (arch_) al.lock();
        // G9_ARCH_TAIL=0 (default 1 = skip): a prompt that keeps all of the slot's last prompt and leaves it only in the
        // reply the slot wrote (an agent's next turn whose history re-tokenizes the reply differently) does not archive the
        // conversation: what it would keep past this prompt is that one reply, which the client has just replaced, and the
        // copy of every KV row to host RAM sat before the first token. A later conversation on this slot still archives
        // this one, as before.
        static const bool arch_tail = !getenv("G9_ARCH_TAIL") || atoi(getenv("G9_ARCH_TAIL")) != 0;
        const bool tail_only = arch_tail && S.prompt_n > 0 && L + 1 >= S.prompt_n && L < S.cur.size();
        if (arch_ && L < S.cur.size() && !tail_only) archive(s, S, L, m);
        // restore a checkpoint when the state went past the shared prefix, covers all of T, is stale after an error, or
        // (MTP) the slot decoded plainly past mtp_n: its MTP KV has no rows for those tokens, so prefill them again
        const bool mtp_stale = mtp_d_ > 0 && L > S.mtp_n;
        // nothing shared: always from a cleared state. A read that failed inside its first chunk left the layers it reached
        // updated while n_past was still 0, the same as an empty slot
        const bool rewind = S.dirty || L == 0 || L < S.cur.size() || L >= (size_t) N || m.n_past() != (int) S.cur.size() || mtp_stale;
        std::vector<int32_t> pre;
        if (rewind) pre.assign(T.begin(), T.begin() + std::min<size_t>(mtp_stale ? std::min(L, S.mtp_n) : L, N - 1));
        // chat resume / base prompts: a kept conversation or base prompt that covers more of T than this slot can give
        bool resumed = false;
        if ((arch_ || base_) && j.r.imgs.empty()) {
            ConvArchive::Ref ref;
            size_t ak = arch_ ? arch_->find(T, (size_t) N - 1, ref) : 0;
            const size_t have = rewind ? S.ck->longest(pre) : L, nb = base_ ? base_->find(T, (size_t) N - 1) : 0;
            std::vector<StateRegion> rows;
            const auto ta = clk::now();
            BaseCache::From bf = BaseCache::From::none;
            if (nb > have && nb > ak && !(rows = m.seq_regions((int) nb)).empty()) bf = base_->load(T, nb, rows, m.state_regions(), st);
            if (bf != BaseCache::From::none) ak = nb;
            if (bf != BaseCache::From::none || (ak > have && !(rows = m.seq_regions((int) ak)).empty())) {
                if (bf == BaseCache::From::none) arch_->load(ref, rows, m.state_regions(), st);
                m.set_n_past((int) ak);
                m.restore_checkpoint_prefix(T.data(), (int) ak);
                m.seq_restored((int) ak);   // text rows: position offset 0, also in the pool positions of a slot that read an image
                S.ck->clear();   // the slot's checkpoints were taken over the rows just replaced
                m.prepare_checkpoint();
                S.ck->save(std::vector<int32_t>(T.begin(), T.begin() + ak), st);
                S.cur.assign(T.begin(), T.begin() + ak);
                S.mtp_n = mtp_d_ > 0 ? ak : 0;
                L = ak;
                resumed = true;
                fprintf(stderr, "g9-server: slot %d: chat resume: %zu tokens restored from %s in %.1f ms\n",
                        s, ak, bf == BaseCache::From::none ? "host RAM" : base_from(bf), std::chrono::duration<double, std::milli>(clk::now() - ta).count());
            }
        }
        if (al.owns_lock()) al.unlock();
        if (!resumed && rewind) {
            const size_t rr = S.ck->restore_longest(pre, st);
            if (rr == 0) m.reset();
            m.set_n_past((int) rr);
            m.restore_checkpoint_prefix(T.data(), (int) rr);
            int po = 0;   // RoPE position offset of T[0 .. rr): each image before rr advances max(nx, ny), not nx * ny
            for (auto & im : j.r.imgs) if (im.at + im.nx * im.ny <= (int) rr) po += std::max(im.nx, im.ny) - im.nx * im.ny;
            m.set_pos_off(po);
            S.cur.assign(T.begin(), T.begin() + rr);
            L = rr;
        }
        out.n_reused = j.gen0 ? j.n_reused0 : (int) L;
        if (ckpt_drop_past()) S.ck->drop_after(L);   // after archive() took what chat resume keeps of them
        S.dirty = true;   // until the prompt is read
        auto & ls = live_[s];
        ls.id_task.store(g_live_seq_.fetch_add(1, std::memory_order_relaxed) + 1, std::memory_order_relaxed);
        ls.n_prompt_tokens.store(N, std::memory_order_relaxed);
        ls.n_prompt_cache.store((int) L, std::memory_order_relaxed);
        ls.n_prompt_processed.store(0, std::memory_order_relaxed);
        ls.n_decoded.store(0, std::memory_order_relaxed);
        ls.max_tokens.store(S.max_new, std::memory_order_relaxed);
        ls.processing.store(true, std::memory_order_release);
        // ---- prefill T[L..N): forward_n chunks (+ MTP pairs); checkpoint after N - 1 tokens
        int nl = 0;
        auto mark_pf = [&](int pos) {
            ls.n_prompt_processed.store(std::max(0, pos - (int) L), std::memory_order_relaxed);
        };
        auto feed_text = [&](int a, int e) {
            if (m.pchunk() > 0 && e - a > NM && !getenv("G9_PREFILL_N")) {   // GEMM prefill
                m.prefill(&T[a], e - a, mtp_d_ > 0);
                if (!own_m) m.set_cus(rd_cus_);   // back on st
                mark_pf(e);
                return;
            }
            while (a < e) {
                // Unlike GEMM prefill, this loop does not call the chunk-boundary yield hook.
                // All split ranks have finished the preceding forward, commit and MTP calls.
                if (m.tsplit()) gone_edge(s, m);
                const int n = std::min(NM, e - a);
                m.forward_n(&T[a], n);
                m.commit(n);
                if (mtp_d_ > 0) {
                    const int HW = m.h_width();   // qwen4exp: the hc-wide residual
                    G9_CK(hipMemcpyAsync(m.hcat(), m.hpend(), HW * 4, hipMemcpyDeviceToDevice, st));
                    if (n > 1) G9_CK(hipMemcpyAsync(m.hcat() + HW, m.h_n(0), (size_t) (n - 1) * HW * 4, hipMemcpyDeviceToDevice, st));
                    G9_CK(hipMemcpyAsync(m.hpend(), m.h_n(n - 1), HW * 4, hipMemcpyDeviceToDevice, st));
                    m.mtp(m.hcat(), &T[a], n, a, false);
                }
                nl = n; a += n;
                mark_pf(a);
            }
        };
        auto feed = [&](int a, int e) {   // T[a, e): text runs and whole images
            for (auto & im : j.r.imgs) {
                const int b = im.at, z = im.at + im.nx * im.ny;
                if (z <= a || b >= e) continue;
                if (b < a || z > e) throw std::runtime_error("internal: a prefill range cuts an image");
                if (a < b) feed_text(a, b);
                m.prefill_embd(im.embd->data(), im.nx, im.ny, mtp_d_ > 0);
                if (!own_m) m.set_cus(rd_cus_);
                nl = 1;
                a = z;
                mark_pf(a);
            }
            if (a < e) feed_text(a, e);
        };
        const int sys_cut = j.r.imgs.empty() ? (j.r.sys_end ? j.r.sys_end : j.r.tool_prefix) : 0;
        if (edit_checkpoint || sys_cut > (int) L)
            S.ck->prefill(T, (int) L, st, feed, [&] { m.prepare_checkpoint(); }, {}, sys_cut, edit_checkpoint);
        else if ((int) L < N - 1) {
            feed((int) L, N - 1);
            m.prepare_checkpoint();
            S.ck->save(std::vector<int32_t>(T.begin(), T.end() - 1), st);
        }
        feed(N - 1, N);
        if (base_ && j.r.imgs.empty() && j.r.sys_end > 0) {
            try { keep_base_prompt(*base_, "base cache", *S.ck, T, j.r.sys_end, [&](int n) { return m.seq_regions(n); }, m.stream()); }
            catch (const std::exception & e) { fprintf(stderr, "g9-server: base prompt not kept: %s\n", e.what()); }
        }
        S.cur = T;
        S.prompt_n = T.size();
        S.mtp_n = mtp_d_ > 0 ? T.size() : 0;
        S.dirty = false;
        const float * row = m.logits_n(nl - 1);
        G9_CK(hipStreamSynchronize(st));   // the stream is non-blocking: the prefill is done here, not just queued (prompt ms / decode tok/s)
        mark_pf(N);
        S.t1 = clk::now();
        out.t_prompt = j.t_prompt0 + std::chrono::duration<double>(S.t1 - t0).count();
        return row;
    }
    // ---- the first token, from its logits row
    void first(int s, const float * row) {
        Slot & S = S_[s];
        Job & j = *S.job;
        const std::vector<int32_t> & T = j.T;
        Qwen35 & m = *m_;
        m.use_slot(s);
        // mode 1 takes the device's top-1, which knows no penalties: with them greedy replies draw from the sampler too (mode 2)
        const bool pen = j.r.sp.penalties();
        S.mode = mtp_d_ <= 0 || (pen && !pen_mtp()) ? 0 : j.r.sp.temp <= 0.f && !pen ? 1 : !getenv("G9_NO_SMTP") ? 2 : 0;
        if (j.resume_sampler) S.smp = std::move(j.resume_sampler);
        else {
            S.smp = std::make_unique<Sampler>(j.r.sp, m.n_vocab());
            if (j.r.grammar) S.smp->set_tool_grammar(*tx, *j.r.grammar);
        }
        S.bl_ok = mtp_d_ > 0;
        S.gstats = g9_grammar_stats();
        S.ctl = SpecCtl();
        S.copy[0] = S.copy[1] = CopyCtl::Reply();
        static const bool lk_on = !getenv("G9_LOOKUP") || atoi(getenv("G9_LOOKUP")) != 0;
        S.learn = S.bl_ok && lk_on && copies();
        if (S.learn) S.stack.begin_reply(S.cur, j.alt.tok);
        if (S.bl_ok) S.ix.sync(S.cur);
        S.lk_run = false;
        if (getenv("G9_DFLASH_LOG") && S.sw.n[0] + S.sw.n[1])   // the slot's last reply
            fprintf(stderr, "g9-server: drafts: mtp %ld cycles %.0f tok/s, dflash2 %ld cycles %.0f tok/s, %ld switches\n", S.sw.n[0], 1e3 * S.sw.rate(0), S.sw.n[1], 1e3 * S.sw.rate(1), S.sw.n_sw);
        S.sw = DraftSwitch();
        if (getenv("G9_LOOKUP_LOG")) for (int b = 0; b < LookupCtl::NB; ++b)
            fprintf(stderr, "g9-server: lookup, match length %d: head %ld cycles %.0f tok/s, lookup %ld cycles %.0f tok/s\n", b,
                    lkc_.arm[b][0].n, 1e3 * lkc_.arm[b][0].rate(), lkc_.arm[b][1].n, 1e3 * lkc_.arm[b][1].rate());
        S.ctl.init(mtp_d_, m.cfg().qwen4 && spec_on, draft_vocab);
        S.stop.init(joint_on);
        S.ctl.toks(T.begin(), T.end());
        if (FILE * f = spec_trace()) {
            fprintf(f, "T"); for (int32_t t : T) fprintf(f, " %d", t);
            fprintf(f, "\nA"); for (int32_t t : j.alt.tok) fprintf(f, " %d", t);
            fputc('\n', f);
        }
        S.ph = m.hpend();
        const int32_t y = pick(S, row);
        S.pt.assign(1, y);
        S.y = y;
        emit(S, y, row);
    }

    // chat resume: slot s's conversation past `keep` tokens is about to be rewritten. Its checkpoints past keep +
    // chat_resume_min - 1 that the slot's KV rows still back (a prefix of cur; with MTP, of the rows its MTP KV holds) go
    // to host RAM with rows [0, the longest). Not after an error (the state may not hold cur) or with image rows.
    void archive(int s, Slot & S, size_t keep, Qwen35 & m) {
        if (m.n_past() != (int) S.cur.size()) return;
        const size_t lim = mtp_d_ > 0 ? std::min(S.cur.size(), S.mtp_n) : S.cur.size();
        std::vector<ConvArchive::Point> pts;
        size_t n = 0;
        S.ck->each_prefix_of(S.cur, keep + (size_t) std::max(1, chat_resume_min) - 1, lim,
                             [&](size_t k, const void * p, bool host) { pts.push_back({k, p, host}); n = std::max(n, k); });
        // the live state too when it is past the last checkpoint (MTP: only while its MTP state is current): a next prompt
        // that repeats the reply (tool-call turns keep it) resumes where the slot stopped, as the slot itself would
        if (lim == S.cur.size() && n < lim && lim >= keep + (size_t) std::max(1, chat_resume_min)) {
            m.prepare_checkpoint();
            pts.push_back({lim, nullptr, false});
            n = lim;
        }
        if (pts.empty() || std::any_of(S.cur.begin(), S.cur.begin() + n, [](int32_t t) { return t < 0; })) return;
        const auto rows = m.seq_regions((int) n);
        if (rows.empty()) return;
        const auto ta = clk::now();
        const bool ok = arch_->put(S.cur, rows, pts, m.stream(), m.state_regions());
        fprintf(stderr, "g9-server: slot %d: chat resume: %s %zu tokens (%zu checkpoint%s) in %.1f ms; %zu kept, %.0f MB\n",
                s, ok ? "kept" : "could not keep", n, pts.size(), pts.size() == 1 ? "" : "s",
                std::chrono::duration<double, std::milli>(clk::now() - ta).count(), arch_->entries(), arch_->bytes_used() / 1048576.0);
    }

    // the long lookup of slot S's tokens then y (nh of them), in those tokens or in the request's numbered lines without
    // their numbers (Job::alt, lookup_strip): Qwen4's follows its copies (LookupTrail) and, without a match there, takes what
    // the slots have read and written before (NgramStack; G9_NGRAM_STACK=0: LookupTrail alone), a dense model's takes the longest
    // match, else the same tables (S.pooled then; G9_NGRAM_STACK=0: nothing)
    int lk_find(Slot & S, int nh, int32_t * out, int nmax, int & c) const {
        auto h = [&](int i) { return i < nh - 1 ? S.cur[i] : S.y; };
        S.ix.extend(S.cur);
        S.pooled = false;
        if (m_->cfg().qwen4) return S.stack.offer_stacked(S.ix, S.job->alt, h, nh, out, nmax, c);
        int at = -1;
        int len = LookupCtl::find_ix(S.ix, true, h, nh, out, nmax, c, at);
        if (!S.job->alt.tok.empty() && len < LookupCtl::CAP) {
            int32_t o2[Qwen35::NMAX];
            int c2 = 0;
            const int l2 = LookupCtl::find_ix(S.job->alt, false, h, nh, o2, std::min(nmax, (int) Qwen35::NMAX), c2, at);
            if (l2 > len) { std::copy(o2, o2 + c2, out); c = c2; len = l2; }
        }
        if (len > 0 && c > 0) return len;
        const int lp = S.learn ? S.stack.offer_pools(h, nh, out, nmax, c) : 0;
        S.pooled = lp > 0;
        return lp;
    }
    // does the model draft from copies at all: Qwen4 and the dense ones
    bool copies() const { return mc_.qwen.qwen4 || !mc_.qwen.moe; }
    // one MTP cycle for slot s (greedy: mode 1, sampled: mode 2), the only active slot
    void mtp_cycle(int s) {
        Slot & S = S_[s];
        if (!S.in_sw && m_->has_dflash() && (int) S.cur.size() + 10 < n_ctx_ && m_->dfl_ready(s)) {   // DraftSwitch picks the drafter
            struct R { bool & b; ~R() { b = false; } } r{S.in_sw};
            S.in_sw = true;
            const auto t0 = clk::now();
            const long a0 = S.job->out.accepted;
            if (S.sw.dflash()) dfl_cycle(s); else mtp_cycle(s);
            S.sw.seen((int) (S.job->out.accepted - a0) + 1, std::chrono::duration<double, std::milli>(clk::now() - t0).count());
            return;
        }
        Job & j = *S.job;
        GenOut & out = j.out;
        Qwen35 & m = *m_;
        m.use_slot(s);
        static const int LKMAX = getenv("G9_LOOKUP_MAX") ? std::min(Qwen35::NMAX - 1, atoi(getenv("G9_LOOKUP_MAX"))) : 4;
        const int Dmax = mtp_d_, NM = Qwen35::NMAX, V = m.n_vocab();
        // G9_VERIFY_N (2 .. NMAX, default NMAX): the most tokens a long lookup's cycle verifies (its drafts + 1).
        // G9_LOOKUP_RUN_MIN (default 7, a whole run at NMAX 8): the fewest drafts a lookup run goes on with, so a match
        // that offers 7 .. NV - 2 tokens still runs without the head (NV - 1 only would end runs that NMAX 8 kept)
        static const int NV = getenv("G9_VERIFY_N") ? std::clamp(atoi(getenv("G9_VERIFY_N")), 2, (int) Qwen35::NMAX) : (int) Qwen35::NMAX;
        static const int LRMIN = std::min(NV - 1, getenv("G9_LOOKUP_RUN_MIN") ? std::max(1, atoi(getenv("G9_LOOKUP_RUN_MIN"))) : 7);
        // G9_LOOKUP_FIRST (default 7, NMAX 8's): the most lookup drafts a plain cycle offers; only a run (the last offer
        // held whole) goes past it. Offering NV - 1 at once lost more on the wide checks that broke early than it kept
        // (UD-Q4_K_XL, two MI25s, NV 16: redit 295 -> 302, mredit 288 -> 301 tok/s with the cap)
        static const int LKFIRST = std::min(NV - 1, getenv("G9_LOOKUP_FIRST") ? std::max(1, atoi(getenv("G9_LOOKUP_FIRST"))) : 7);
        // G9_LOOKUP_WIDE_LEN (default 24, LookupCtl's longest bucket): a run goes past LKFIRST drafts only on a match of
        // this many tokens or more (a file copied back); shorter ones offer what a plain cycle does, so other replies
        // draft as NMAX 8 did (prose, think, code: the same drafts accepted a cycle as 9aff9be)
        static const int LKWIDE = getenv("G9_LOOKUP_WIDE_LEN") ? atoi(getenv("G9_LOOKUP_WIDE_LEN")) : 24;
        if (m.n_past() + Dmax + 1 >= n_ctx_) { out.finish = "length"; S.done = true; return; }
        std::vector<int32_t> d(NM), in(NM), ys(NM), nd(NM);
        std::vector<float> vs(NM);
        // a lookup run (G9_LOOKUP_RUN, default on; Qwen4): after a cycle that took a long lookup's drafts and kept all of
        // them, a match with LRMIN or more tokens to offer (past LKFIRST on a long match only) is checked without the MTP head (whose draft 0 only confirms the
        // match): the pairs wait in the slot's rows (hb, as DFlash2 cycles keep them) and the head reads them in one pass
        // when the run ends (feed_pairs: past 32 pairs on the prefill's GEMMs). Not near the host KV's next copy, or with
        // hb nearly full. It only picks drafts: the replies are the same.
        static const bool lk_on = !getenv("G9_LOOKUP") || atoi(getenv("G9_LOOKUP")) != 0;
        static const bool lk_run_on = !getenv("G9_LOOKUP_RUN") || atoi(getenv("G9_LOOKUP_RUN")) != 0;
        if (lk_run_on && lk_on && S.lk_run && m.cfg().qwen4 && S.ctl.ngk == 0 &&
            S.pt.size() + NV + 1 <= (size_t) HBC && m.rows_to_flush() > NV + 1) {
            const auto r0 = clk::now();
            const int nh = (int) S.cur.size() + 1;
            int lc = 0;
            const int len = lk_find(S, nh, nd.data(), NV - 1, lc);
            const auto r1 = clk::now();
            if (len < LKWIDE) lc = std::min(lc, LKFIRST);
            if (len > 0 && lc >= LRMIN && m.n_past() + lc + 1 < n_ctx_) {
                own(S);   // the pairs waiting so far to hb; this cycle's go after them
                std::copy(nd.begin(), nd.begin() + lc, d.begin());
                in[0] = S.y;
                for (int k = 0; k < lc; ++k) in[k + 1] = d[k];
                const auto r2 = clk::now();
                m.forward_n(in.data(), lc + 1);
                const auto r3 = verified();
                S.keep_pairs = true;
                struct R { bool & b; ~R() { b = false; } } r{S.keep_pairs};
                const long acc0 = out.accepted;
                settle(s, d, lc, -1, lc, -1);
                const int got = (int) (out.accepted - acc0);
                S.lk_run = got == lc;
                if (prof_) pf_mtp_[1].add(lc + 1, MtpProf::ms(r0, r1), MtpProf::ms(r1, r2), MtpProf::ms(r2, r3), MtpProf::ms(r3, clk::now()));
                trace(S, lc, 9, lc, 0, std::chrono::duration<double, std::milli>(clk::now() - r0).count(), got, nullptr);
                lkc_.seen(LookupCtl::bucket(len), true, got + 1, std::chrono::duration<double, std::milli>(clk::now() - r0).count());
                return;
            }
        }
        S.lk_run = false;
        const auto p0 = clk::now();
        if ((int) S.pt.size() > NM) feed_pairs(s, NM);
        const int np = (int) S.pt.size();
        SpecCtl & ctl = S.ctl;
        // gap g (as g9-gen): adaptive depth, draft k + 1 only while draft k's top-1 logit leads its top-2 by >= g
        // (a head file's gap: DraftStop). 0: leave draft k out, 1: it is the last, 2: go on
        const float gap = mtp_gap;
        float ld[Qwen35::NMAX] = {};   // each head draft's lead
        auto draft = [&](const float * lg, int k) {
            if (gap <= 0) { m.topk_rows(lg, 0, 1, 1, &d[k], &vs[0], m.mtp_nlog()); return 2; }
            int32_t t[2]; float v[2];
            m.topk_rows(lg, 0, 1, 2, t, v, m.mtp_nlog()); d[k] = t[0]; ld[k] = v[0] - v[1];
            return S.stop.on ? S.stop.see(k, ld[k]) : ld[k] >= gap ? 2 : 1;
        };
        // lookup drafts over cur then y (spec_ctl.h; G9_NGRAM): fixed tokens like the MTP head's, so the accept rules
        // below are unchanged (greedy: plain decode's text; sampled: draft k kept with p(draft), else a draw without it)
        const int nh = (int) S.cur.size() + 1;
        int ng = ctl.lookup([&](int i) { return i < nh - 1 ? S.cur[i] : S.y; }, nh, nd.data(), LKMAX);
        const bool dense = !m.cfg().qwen4 && !m.cfg().moe;   // CopyCtl chooses
        int lc = 0, lb = -1;   // a long match (LookupCtl): its tokens, its length's bucket
        const auto lt0 = clk::now();
        if (lk_on && ng == 0 && ctl.ngk == 0 && (m.cfg().qwen4 || !m.cfg().moe)) {
            const int len = lk_find(S, nh, nd.data(), LKFIRST, lc);
            if (len > 0 && lc > 0 && m.n_past() + lc + 1 < n_ctx_) lb = LookupCtl::bucket(len);
            if (dense) {
                for (auto & r : S.copy) r.score([&](int i) { return i < nh - 1 ? S.cur[i] : S.y; }, nh);
                if (lb >= 0) S.copy[S.pooled].match(nd.data(), lc, nh);
            }
        }
        const auto p1 = clk::now();
        // Save raw lookup candidates before MTP draft-0 agreement filtering so Qwen4 G9_Q4_HYBRID_TREE=1 can
        // verify MTP (Branch A) and disagreeing Lookup (Branch B) together in a single verify_tree() call.
        int raw_lk_n = 0;
        int32_t raw_lk[Qwen35::NMAX] = {};
        if (ng > 0 && m.n_past() + ng + 1 < n_ctx_) {
            raw_lk_n = std::min(ng, (int) Q4TreeSpec::MAX_NODES - 1);
            std::copy(nd.begin(), nd.begin() + raw_lk_n, raw_lk);
        } else if (lb >= 0 && lc > 0) {
            raw_lk_n = std::min(lc, (int) Q4TreeSpec::MAX_NODES - 1);
            std::copy(nd.begin(), nd.begin() + raw_lk_n, raw_lk);
        }
        if (ng > 0 && m.n_past() + ng + 1 >= n_ctx_) ng = 0;
        const bool d0 = ng == 0 || ctl.mtp_first();
        m.mtp_vocab = ctl.draft_vocab();
        const float * lgd = m.mtp(S.ph, S.pt.data(), np, m.n_past() - np + 1, d0);
        int more = d0 ? draft(lgd, 0) : 0;
        const int32_t md0 = d0 ? d[0] : -1;
        ng = ctl.take(ng, nd.data(), md0);
        if (lb >= 0 && nd[0] != md0) lb = -1;   // the head disagrees: no offer
        if (lb >= 0 && dense) ng = cpc_.pick(S.copy[S.pooled], lc, Dmax);
        else if (lb >= 0 && lkc_.pick(lb)) { ng = lc; S.lk_run = true; }
        if (ng > 0) std::copy(nd.begin(), nd.begin() + ng, d.begin());
        int dd = ng > 0 ? ng : more > 0;
        for (int k = 1; ng == 0 && k < std::min(Dmax, ctl.mtp_depth()) && more == 2; ++k) {
            lgd = m.mtp(m.mtp_h(), &d[k - 1], 1, m.n_past() + k, true);
            more = draft(lgd, k);
            dd += more > 0;
        }
        // Wave 26 Track F: Qwen4 opt-in 2-branch Hybrid Token-Tree (MTP Branch A + disagreeing Lookup Branch B).
        if (m.cfg().qwen4 && q4_tree_env_.enabled && q4_hybrid_tree_ && S_.size() == 1 &&
            ng == 0 && dd >= 1 && raw_lk_n > 0 && md0 >= 0 && raw_lk[0] != md0) {
            const int max_w = std::min(q4_tree_env_.width > 0 ? q4_tree_env_.width : 12,
                                       std::min((int) Q4TreeSpec::MAX_NODES, n_ctx_ - 2 - m.n_past()));
            if (max_w >= dd + 2) {
                const int b_len = std::min(raw_lk_n, max_w - 1 - dd);
                Q4TreeSpec tree = Q4TreeSpec::build_hybrid(S.y, d.data(), dd, raw_lk, b_len, max_w);
                if (g9_grammar_spec_enabled() && S.smp && S.smp->constrained())
                    g9_q4_tree_filter_grammar(*S.smp, tree, S.gstats);
                if (tree.valid() && tree.n >= 2 && !tree.is_linear()) {
                    const auto lt1 = clk::now();
                    m.verify_tree(tree);
                    const auto p3 = verified();
                    const long acc0 = out.accepted;
                    settle_tree(s, tree, d.data(), dd, md0, 0);
                    if (prof_) pf_mtp_[0].add(tree.n, MtpProf::ms(lt0, p1), MtpProf::ms(p0, lt0) + MtpProf::ms(p1, lt1), MtpProf::ms(lt1, p3), MtpProf::ms(p3, clk::now()));
                    const double lms = std::chrono::duration<double, std::milli>(clk::now() - lt0).count();
                    trace(S, 0, lb, tree.n - 1, std::chrono::duration<double, std::milli>(lt1 - lt0).count(), lms, (int) (out.accepted - acc0), ld);
                    return;
                }
            }
        }
        // Wave 24 Track B + Wave 26 Track F: optional grammar jump-forward / draft filtering
        if (g9_grammar_spec_enabled() && S.smp && S.smp->constrained()) {
            const int cap = std::min(Dmax, n_ctx_ - 2 - m.n_past());
            if (cap > 0) {
                const g9_grammar_stats gs0 = S.gstats;
                dd = g9_grammar_augment_drafts(*S.smp, d.data(), dd, cap, &S.gstats);
                g9_met_record_grammar(gs0, S.gstats);
            }
        }
        const int D = dd;   // drafts this cycle
        const auto lt1 = clk::now();
        in[0] = S.y;
        for (int k = 0; k < D; ++k) in[k + 1] = d[k];
        m.forward_n(in.data(), D + 1);
        const auto p3 = verified();
        const long acc0 = out.accepted;
        settle(s, d, D, md0, ng, -1);
        if (prof_) pf_mtp_[0].add(D + 1, MtpProf::ms(lt0, p1), MtpProf::ms(p0, lt0) + MtpProf::ms(p1, lt1), MtpProf::ms(lt1, p3), MtpProf::ms(p3, clk::now()));
        const double lms = std::chrono::duration<double, std::milli>(clk::now() - lt0).count();
        trace(S, ng, lb, D, std::chrono::duration<double, std::milli>(lt1 - lt0).count(), lms, (int) (out.accepted - acc0), ld);
        if (lb >= 0) lkc_.seen(lb, ng > 0, (int) (out.accepted - acc0) + 1, lms);   // dense: for the log only
        S.lk_run = S.lk_run && ng > 0 && out.accepted - acc0 == D;
        if (dense && lk_on) cpc_.seen(ng > 0, D + 1, lms);
    }
    void trace(const Slot & S, int ng, int lb, int D, double dms, double ms, int got, const float * ld) {
        FILE * f = spec_trace();
        if (!f) return;
        fprintf(f, "C %d %d %d %d %.3f %.3f %d", (int) S.cur.size() - got - 1, ng, lb, D, dms, ms, got);
        for (int k = 0; ld && k < (ng > 0 ? 1 : D); ++k) fprintf(f, " %.2f", ld[k]);
        fprintf(f, " |");
        for (int k = got; k > 0; --k) fprintf(f, " %d", S.cur[S.cur.size() - k]);
        fprintf(f, " %d\n", S.y);
        fflush(f);
    }
    LookupCtl lkc_;   // lookup or head drafts, by measured rate, over all replies
    CopyCtl cpc_;     // the same choice on a dense model
    // one cycle on a DFlash2 block: the w of its 7 drafts that promise the most tokens a ms (dfl_ctl.h), or the lookup's
    // drafts when they start like the block and go further. The MTP pairs are kept for the head (as plain steps do).
    void dfl_cycle(int s) {
        Slot & S = S_[s];
        Qwen35 & m = *m_;
        constexpr int P = DflCtl::P;
        const int need_room = (m.cfg().qwen4 && q4_tree_env_.enabled) ? std::max(P + 1, (int) Q4TreeSpec::MAX_NODES) : (P + 1);
        make_room({s}, need_room);   // MTP pairs to the slot's own rows
        own(S);
        m.use_slot(s);
        const auto t0 = clk::now();
        std::vector<int32_t> d(Q4TreeSpec::MAX_NODES), nd(Q4TreeSpec::MAX_NODES), in(Q4TreeSpec::MAX_NODES + 1);
        float conf[P] = {};
        // Forced-span grammar jump before burning a DFlash-2 draft pass (G9_GRAMMAR_JUMP=1).
        if (g9_grammar_spec_enabled() && S.smp && S.smp->constrained()) {
            const int cap = std::min((int) Q4TreeSpec::MAX_NODES - 1, n_ctx_ - 2 - m.n_past());
            const g9_grammar_stats gs0 = S.gstats;
            const int gj = g9_grammar_try_jump(*S.smp, d.data(), cap, 2, &S.gstats);
            g9_met_record_grammar(gs0, S.gstats);
            if (gj >= 2) {
                in[0] = S.y;
                for (int k = 0; k < gj; ++k) in[k + 1] = d[k];
                m.forward_n(in.data(), gj + 1);
                S.keep_pairs = true;
                struct R { bool & b; ~R() { b = false; } } r{S.keep_pairs};
                R by{S.dfl_now};
                S.dfl_now = true;
                settle(s, d, gj, d[0], 0, -1);
                return;
            }
        }
        // Wave 26 Track F: Qwen4 opt-in DFlash-2 top-K + optional Lookup/NgramStack Hybrid Token-Tree (G9_Q4_TREE=1).
        if (m.cfg().qwen4 && q4_tree_env_.enabled && S_.size() == 1) {
            const int max_w = std::min(q4_tree_env_.width > 0 ? q4_tree_env_.width : 12,
                                       std::min((int) Q4TreeSpec::MAX_NODES, n_ctx_ - 2 - m.n_past()));
            if (max_w >= 4) {
                const int K = q4_tree_env_.branch_k;
                int32_t ids[P * 4] = {};
                float probs[P * 4] = {};
                m.dfl_draft_tree(s, S.y, K, ids, probs, S.ctl.draft_vocab());
                const auto t1 = clk::now();
                std::vector<std::vector<TreeCand>> pos_cands((size_t) P);
                for (int r = 0; r < P; ++r) {
                    d[r] = ids[r * K];
                    conf[r] = probs[r * K];
                    pos_cands[(size_t) r].reserve((size_t) K);
                    for (int k = 0; k < K; ++k) pos_cands[(size_t) r].push_back({ids[r * K + k], probs[r * K + k]});
                }
                TokenTree tt = build_optimal_tree(S.y, pos_cands, max_w);
                static const bool lk = !getenv("G9_DFLASH_LOOKUP") || atoi(getenv("G9_DFLASH_LOOKUP")) != 0;
                if (q4_hybrid_tree_ && lk) {
                    const int nh = (int) S.cur.size() + 1;
                    int lc = 0;
                    int lk_n = S.ctl.lookup([&](int i) { return i < nh - 1 ? S.cur[i] : S.y; }, nh, nd.data(), max_w - 1);
                    if (lk_n <= 0) {
                        const int len = lk_find(S, nh, nd.data(), max_w - 1, lc);
                        if (len > 0 && lc > 0) lk_n = lc;
                    }
                    if (lk_n > 0) (void) merge_hybrid_branch(tt, nd.data(), lk_n, max_w, 0.85f);
                }
                Q4TreeSpec tree = Q4TreeSpec::from_token_tree_clamped(tt, max_w);
                if (g9_grammar_spec_enabled() && S.smp && S.smp->constrained())
                    g9_q4_tree_filter_grammar(*S.smp, tree, S.gstats);
                if (tree.valid() && tree.n >= 2 && !tree.is_linear()) {
                    m.verify_tree(tree);
                    S.keep_pairs = true;
                    struct R { bool & b; ~R() { b = false; } } r{S.keep_pairs};
                    const long acc0 = S.job->out.accepted;
                    R by{S.dfl_now};
                    S.dfl_now = true;
                    settle_tree(s, tree, d.data(), P, d[0], 0);
                    const int a = (int) (S.job->out.accepted - acc0);
                    auto ms = [](clk::time_point a, clk::time_point b) { return (float) std::chrono::duration<double, std::milli>(b - a).count(); };
                    S.dc.time(tree.n, ms(t0, t1), ms(t1, clk::now()));
                    S.dc.seen(conf, std::min(P, tree.max_depth()), a);
                    return;
                }
                // Tree collapsed to linear or single node: fall through to exact linear verify with rank-0 spine.
                int w = tree.valid() && tree.n >= 2 ? (tree.n - 1) : S.dc.pick(conf);
                if (tree.valid() && tree.n >= 2) {
                    for (int k = 0; k < w; ++k) d[k] = tree.tokens[k + 1];
                }
                if (g9_grammar_spec_enabled() && S.smp && S.smp->constrained()) {
                    const int cap = std::min(P, n_ctx_ - 2 - m.n_past());
                    if (cap > 0) {
                        const g9_grammar_stats gs0 = S.gstats;
                        w = g9_grammar_augment_drafts(*S.smp, d.data(), w, cap, &S.gstats);
                        g9_met_record_grammar(gs0, S.gstats);
                    }
                }
                const int32_t d0 = w > 0 ? d[0] : -1;
                in[0] = S.y;
                for (int k = 0; k < w; ++k) in[k + 1] = d[k];
                m.forward_n(in.data(), w + 1);
                S.keep_pairs = true;
                struct R { bool & b; ~R() { b = false; } } r{S.keep_pairs};
                const long acc0 = S.job->out.accepted;
                R by{S.dfl_now};
                S.dfl_now = true;
                settle(s, d, w, d0, 0, -1);
                const int a = (int) (S.job->out.accepted - acc0);
                auto ms = [](clk::time_point a, clk::time_point b) { return (float) std::chrono::duration<double, std::milli>(b - a).count(); };
                S.dc.time(w + 1, ms(t0, t1), ms(t1, clk::now()));
                S.dc.seen(conf, std::min(P, w), a);
                return;
            }
        }
        m.dfl_draft(&s, &S.y, 1, d.data(), conf, S.ctl.draft_vocab());
        const auto t1 = clk::now();
        int w = S.dc.pick(conf), ng = 0;
        const int nh = (int) S.cur.size() + 1;
        static const bool lk = !getenv("G9_DFLASH_LOOKUP") || atoi(getenv("G9_DFLASH_LOOKUP")) != 0;
        if (lk) {
            ng = S.ctl.lookup([&](int i) { return i < nh - 1 ? S.cur[i] : S.y; }, nh, nd.data(), P);
            ng = S.ctl.take(ng, nd.data(), d[0]);
            if (ng > w) { std::copy(nd.begin(), nd.begin() + ng, d.begin()); w = ng; } else ng = 0;
        }
        // Wave 24 Track B + Wave 26 Track F: optional grammar jump-forward / draft filtering in DFlash2 path
        if (g9_grammar_spec_enabled() && S.smp && S.smp->constrained()) {
            const int cap = std::min(P, n_ctx_ - 2 - m.n_past());
            if (cap > 0) {
                const g9_grammar_stats gs0 = S.gstats;
                w = g9_grammar_augment_drafts(*S.smp, d.data(), w, cap, &S.gstats);
                g9_met_record_grammar(gs0, S.gstats);
            }
        }
        const int32_t d0 = d[0];
        in[0] = S.y;
        for (int k = 0; k < w; ++k) in[k + 1] = d[k];
        m.forward_n(in.data(), w + 1);
        S.keep_pairs = true;
        struct R { bool & b; ~R() { b = false; } } r{S.keep_pairs};
        const long acc0 = S.job->out.accepted;
        R by{S.dfl_now};
        S.dfl_now = true;
        settle(s, d, w, d0, ng, -1);
        const int a = (int) (S.job->out.accepted - acc0);
        auto ms = [](clk::time_point a, clk::time_point b) { return (float) std::chrono::duration<double, std::milli>(b - a).count(); };
        S.dc.time(w + 1, ms(t0, t1), ms(t1, clk::now()));
        if (!ng) S.dc.seen(conf, w, a);
    }
    // Wave 26 Track F: lossless greedy & sampled path resolution + commit_tree() for Qwen4 G9_Q4_TREE=1.
    // Preserves bit-identical sampling, thinking-budget rollback, DFlash-2 tap feed (inside commit_tree),
    // non-contiguous MTP hidden-state gathering, and SpecCtl/LookupTrail accounting.
    void settle_tree(int s, const Q4TreeSpec & tree, const int32_t * primary, int primary_n, int32_t md0, int ng) {
        Slot & S = S_[s];
        GenOut & out = S.job->out;
        SpecCtl & ctl = S.ctl;
        Qwen35 & m = *m_;
        const int V = m.n_vocab();
        const float * const L0 = m.logits_n(0);
        int acc_nodes[Q4TreeSpec::MAX_NODES] = {};
        int32_t acc_toks[Q4TreeSpec::MAX_NODES] = {};
        acc_nodes[0] = 0;
        acc_toks[0] = tree.tokens[0];
        int a = 0;
        int32_t nxt = -1;
        const Job & jb = *S.job;
        const bool may_wrap = jb.think_budget > 0 &&
                              (jb.in_think || std::find(tree.tokens + 1, tree.tokens + tree.n, jb.r.think_start) != tree.tokens + tree.n);
        if (may_wrap) S.smp->checkpoint();
        if (S.mode == 1) {
            std::vector<int32_t> ys((size_t) tree.n);
            std::vector<float> vs((size_t) tree.n);
            m.topk_rows(L0, V, tree.n, 1, ys.data(), vs.data());
            int u = 0;
            for (;;) {
                const int32_t t = constrain(S, ys[(size_t) u], L0 + (size_t) u * V);
                S.smp->accept(t);
                const int child = tree.find_child(u, t);
                if (child < 0) { nxt = t; break; }
                ++a;
                acc_nodes[a] = child;
                acc_toks[a] = t;
                u = child;
            }
        } else {
            Rows R = fetch(S, L0, tree.n, tree.tokens + 1, tree.n - 1);
            int u = 0;
            for (;;) {
                const int32_t t = draw(S, R, u);
                S.smp->accept(t);
                const int child = tree.find_child(u, t);
                if (child < 0) { nxt = t; break; }
                ++a;
                acc_nodes[a] = child;
                acc_toks[a] = t;
                u = child;
            }
        }
        const int acc = a;
        for (int k = 0; k < acc; ++k) {
            if (!emit(S, acc_toks[k + 1], L0 + (size_t) acc_nodes[k] * V)) {
                a = k;
                nxt = acc_toks[k + 1];
                break;
            }
        }
        if (!S.done) emit(S, nxt, L0 + (size_t) acc_nodes[a] * V);
        if (may_wrap) S.smp->rollback(a + 1);
        m.commit_tree(tree, acc_nodes, a + 1);   // compacts KV/QSA/GDN/PLE and runs dfl_feed_tree()
        g_met.tree_verify_cycles.fetch_add(1, std::memory_order_relaxed);
        bool alt_hit = false;
        for (int k = 0; k < a; ++k) {
            if (!primary || k >= primary_n || acc_toks[k + 1] != primary[k]) { alt_hit = true; break; }
        }
        if (alt_hit) g_met.tree_alt_recoveries.fetch_add(1, std::memory_order_relaxed);
        ctl.seen(md0, md0 >= 0 && (a > 0 ? acc_toks[1] : nxt) == md0, ng, acc);
        for (int k = 0; k < a; ++k) ctl.tok(acc_toks[k + 1]);
        ctl.tok(nxt);
        S.cur.push_back(S.y);
        for (int k = 0; k < a; ++k) S.cur.push_back(acc_toks[k + 1]);
        if (S.learn) S.stack.observe_tokens(&S.cur[S.cur.size() - (size_t) a - 1], a + 1);
        if (!S.keep_pairs) S.mtp_n = sched_ ? S.cur.size() - a : S.cur.size();
        ++out.cycles; out.accepted += acc;
        GenOut::Drafts & by = out.by[ng > 0 ? 1 : S.dfl_now ? 2 : 0];
        ++by.cycles; by.tokens += tree.n - 1; by.kept += acc;
        S.y = nxt;
        const size_t HW = (size_t) m.h_width();
        bool contiguous = true;
        for (int k = 0; k <= a; ++k) if (acc_nodes[k] != k) { contiguous = false; break; }
        if (S.keep_pairs) {
            const size_t base = S.pt.size();
            if (contiguous) {
                G9_CK(hipMemcpyAsync(S.hb.as<float>() + base * HW, m.h_n(0), (size_t) (a + 1) * HW * 4, hipMemcpyDeviceToDevice, m.stream()));
            } else {
                for (int k = 0; k <= a; ++k)
                    G9_CK(hipMemcpyAsync(S.hb.as<float>() + (base + (size_t) k) * HW, m.h_n(acc_nodes[k]), HW * 4, hipMemcpyDeviceToDevice, m.stream()));
            }
            for (int k = 0; k < a; ++k) S.pt.push_back(acc_toks[k + 1]);
            S.pt.push_back(nxt);
            return;
        }
        if (contiguous) {
            S.ph = m.h_n(0); S.in_model = true;
        } else {
            for (int k = 0; k <= a; ++k)
                G9_CK(hipMemcpyAsync(S.hb.as<float>() + (size_t) k * HW, m.h_n(acc_nodes[k]), HW * 4, hipMemcpyDeviceToDevice, m.stream()));
            S.ph = S.hb.as<float>(); S.in_model = false;
        }
        S.pt.clear();
        for (int k = 0; k < a; ++k) S.pt.push_back(acc_toks[k + 1]);
        S.pt.push_back(nxt);
    }
    // after the verify of y, d[0 .. D): how many drafts hold, the next token, the commit. col: verify_batch's first column
    // of the slot (-1: a forward_n)
    void settle(int s, const std::vector<int32_t> & d, int D, int32_t md0, int ng, int col) {
        Slot & S = S_[s];
        GenOut & out = S.job->out;
        SpecCtl & ctl = S.ctl;
        Qwen35 & m = *m_;
        const int V = m.n_vocab(), c0 = std::max(0, col);
        const float * const L0 = m.logits_n(c0);
        int a = 0;
        int32_t nxt = -1;
        // the sampler accepts this cycle's drafts before the reply takes them, and the thinking may reach its budget at one of
        // them (emit): the ones past it are then taken back, or they would stay in the penalties' window and shift each later draw's index
        const Job & jb = *S.job;
        const bool may_wrap = jb.think_budget > 0 && (jb.in_think || std::find(d.begin(), d.begin() + D, jb.r.think_start) != d.begin() + D);
        if (may_wrap) S.smp->checkpoint();
        if (S.mode == 1) {
            std::vector<int32_t> ys(D + 1);
            std::vector<float> vs(D + 1);
            m.topk_rows(L0, V, D + 1, 1, ys.data(), vs.data());
            const float * L = L0;
            for (; a < D; ++a) {
                ys[a] = constrain(S, ys[a], L + (size_t) a * V);
                if (d[a] != ys[a]) break;
                S.smp->accept(d[a]);
            }
            nxt = a < D ? ys[a] : constrain(S, ys[D], L + (size_t) D * V);
            S.smp->accept(nxt);
        } else {   // sampled MTP: draft k kept only when it is the sampler's own draw at that index (as plain decode)
            Rows R = fetch(S, L0, D + 1, d.data(), D);
            for (; a < D; ++a) {
                const int32_t t = draw(S, R, a);
                if (t != d[a]) { nxt = t; break; }
                S.smp->accept(t);
            }
            if (nxt < 0) nxt = draw(S, R, D);
            S.smp->accept(nxt);
        }
        // emitted before the commit: when the reply ends inside this cycle, only the tokens before its last one are kept, as
        // plain decode leaves the slot. The next turn then continues from the same point whichever way the reply was made.
        const int acc = a;
        for (int k = 0; k < acc; ++k) if (!emit(S, d[k], L0 + (size_t) k * V)) { a = k; nxt = d[k]; break; }
        if (!S.done) emit(S, nxt, L0 + (size_t) a * V);
        if (may_wrap) S.smp->rollback(a + 1);   // the a drafts and nxt are what the reply took
        if (col < 0) m.commit(a + 1); else m.commit_col(s, col, a + 1);
        ctl.seen(md0, md0 >= 0 && (a > 0 ? d[0] : nxt) == md0, ng, acc);
        for (int k = 0; k < a; ++k) ctl.tok(d[k]);
        ctl.tok(nxt);
        S.cur.push_back(S.y);
        for (int k = 0; k < a; ++k) S.cur.push_back(d[k]);
        if (S.learn) S.stack.observe_tokens(&S.cur[S.cur.size() - (size_t) a - 1], a + 1);
        if (!S.keep_pairs) S.mtp_n = sched_ ? S.cur.size() - a : S.cur.size();
        ++out.cycles; out.accepted += acc;
        GenOut::Drafts & by = out.by[ng > 0 ? 1 : S.dfl_now ? 2 : 0];
        ++by.cycles; by.tokens += D; by.kept += acc;
        S.y = nxt;
        if (S.keep_pairs) {   // appended to the slot's own rows
            const size_t HW = m.h_width();
            G9_CK(hipMemcpyAsync(S.hb.as<float>() + S.pt.size() * HW, m.h_n(c0), (size_t) (a + 1) * HW * 4, hipMemcpyDeviceToDevice, m.stream()));
            S.pt.insert(S.pt.end(), d.begin(), d.begin() + a); S.pt.push_back(nxt);
            return;
        }
        S.ph = m.h_n(c0); S.in_model = true;
        S.pt.assign(d.begin(), d.begin() + a); S.pt.push_back(nxt);
    }

    // Multi-slot batched speculative verification for 2 .. bmax_ slots (Qwen35::verify_batch, up to NMAX = 24 columns in
    // one trunk forward pass, G9_Q4_BATCH_SPEC=1 default). Each MTP slot gets at least 1 draft (head or lookup), plus extra
    // drafts from the remaining column budget while top-1 leads top-2 by G9_PAIR_GAP; any non-MTP slot in act gets 1 column.
    bool can_pair(const std::vector<int> & act, const std::vector<int> & mt) {
        const int B = (int) act.size(), M = (int) mt.size();
        if (B < 2 || B > bmax_ || M < 2 || !m_->can_verify_batch_n(B + M, 2)) return false;
        for (int s : act) if ((int) S_[s].cur.size() + 4 >= n_ctx_) return false;
        return true;
    }
    void mtp_pair(const std::vector<int> & sl) {
        Qwen35 & m = *m_;
        const int ns = (int) sl.size();
        stash();
        static const float gap2 = getenv("G9_PAIR_GAP") ? (float) atof(getenv("G9_PAIR_GAP")) : 1.0f;
        static const int batch_cols = getenv("G9_Q4_BATCH_COLS") ? std::max(4, std::min((int) Qwen35::NMAX, atoi(getenv("G9_Q4_BATCH_COLS")))) : (int) Qwen35::NMAX;
        static const bool lk_on = !getenv("G9_LOOKUP") || atoi(getenv("G9_LOOKUP")) != 0;
        const int budget = std::min((int) Qwen35::NMAX, batch_cols);
        bool is_mt[Qwen35::BMAX] = {};
        int n_mt = 0;
        for (int g = 0; g < ns; ++g) {
            const Slot & S = S_[sl[g]];
            is_mt[g] = S.mode != 0 && S.bl_ok;
            if (is_mt[g]) ++n_mt;
        }
        int extra_budget = std::max(0, budget - ns - n_mt);
        std::vector<int32_t> d[Qwen35::BMAX], in;
        int32_t md0[Qwen35::BMAX] = {};
        int ng_used[Qwen35::BMAX] = {};
        const int per_mt_extra = n_mt > 0 ? extra_budget / n_mt : 0;
        int rem_extra = n_mt > 0 ? extra_budget % n_mt : 0;
        int left_mt = n_mt;
        for (int g = 0; g < ns; ++g) {
            if (!is_mt[g]) continue;
            Slot & S = S_[sl[g]];
            m.use_slot(sl[g]);
            if ((int) S.pt.size() > Qwen35::NMAX) feed_pairs(sl[g], Qwen35::NMAX);
            const int np = (int) S.pt.size();
            const int take_rem = rem_extra > 0 ? (rem_extra + left_mt - 1) / left_mt : 0;
            rem_extra -= take_rem;
            --left_mt;
            const int share = 1 + per_mt_extra + take_rem;
            const int ctx_room = std::max(0, n_ctx_ - (int) S.cur.size() - 3);
            const int max_d = std::min({share, ctx_room, (int) Qwen35::NMAX - ns});
            if (max_d < 1) continue;
            // Check lookup n-gram drafts first (confirmed against head draft 0 below)
            std::vector<int32_t> nd(max_d);
            const int nh = (int) S.cur.size() + 1;
            int ng = lk_on ? S.ctl.lookup([&](int i) { return i < nh - 1 ? S.cur[i] : S.y; }, nh, nd.data(), max_d) : 0;
            if (ng > max_d) ng = max_d;
            float v[2];
            int32_t t[2];
            m.mtp_vocab = S.ctl.draft_vocab();
            m.topk_rows(m.mtp(S.ph, S.pt.data(), np, m.n_past() - np + 1, true), 0, 1, 2, t, v, m.mtp_nlog());
            md0[g] = t[0];
            ng = S.ctl.take(ng, nd.data(), md0[g]);
            if (ng > 0 && ng <= max_d && m.can_verify_batch_n(budget, 1 + ng)) {
                d[g].assign(nd.begin(), nd.begin() + ng);
                ng_used[g] = ng;
            } else {
                d[g].push_back(t[0]);
                const int hlim = std::min({max_d, mtp_d_, S.ctl.mtp_depth()});
                float lead = v[0] - v[1];
                for (int k = 1; k < hlim && gap2 >= 0 && m.can_verify_batch_n(budget, 1 + k + 1); ++k) {
                    const int more = S.stop.on ? S.stop.see(k - 1, lead) : (lead >= gap2 ? 2 : 1);
                    if (more < 2) break;
                    int32_t tk[2]; float tv[2];
                    m.topk_rows(m.mtp(m.mtp_h(), &d[g][k - 1], 1, m.n_past() + k, true), 0, 1, 2, tk, tv, m.mtp_nlog());
                    d[g].push_back(tk[0]);
                    lead = tv[0] - tv[1];
                }
            }
            // Give any unused extra columns from this slot to later slots in the batch
            const int unused = share - (int) d[g].size();
            if (unused > 0) rem_extra += unused;
        }
        int off[Qwen35::BMAX], n[Qwen35::BMAX], total = 0;
        for (int g = 0; g < ns; ++g) {
            off[g] = total;
            n[g] = 1 + (int) d[g].size();
            in.push_back(S_[sl[g]].y);
            for (int32_t dk : d[g]) in.push_back(dk);
            total += n[g];
        }
        m.verify_batch(sl.data(), n, in.data(), ns);
        for (int g = 0; g < ns; ++g) {
            if (is_mt[g] && !d[g].empty()) {
                settle(sl[g], d[g], (int) d[g].size(), md0[g], ng_used[g], off[g]);
            } else {
                Slot & S = S_[sl[g]];
                const float * row = m.logits_n(off[g]);
                const int32_t nxt = pick(S, row);
                m.commit_col(sl[g], off[g], 1);
                S.cur.push_back(S.y);
                if (S.learn) S.stack.observe_tokens(&S.y, 1);
                S.y = nxt;
                if (S.bl_ok && S.pt.size() < (size_t) HBC) {
                    own(S);
                    const size_t HW = m.h_width();
                    G9_CK(hipMemcpyAsync(S.hb.as<float>() + S.pt.size() * HW, m.h_n(off[g]), HW * 4, hipMemcpyDeviceToDevice, m.stream()));
                    S.pt.push_back(nxt);
                    S.ctl.tok(nxt);
                } else { S.bl_ok = false; S.pt.clear(); S.in_model = false; }
                if (emit(S, nxt, row) && (int) S.cur.size() + 1 >= n_ctx_) { S.job->out.finish = "length"; S.done = true; }
            }
        }
    }

    // pairs still in the model's h rows to their slot's own buffer: before any model call for another slot
    void stash(int except = -1) {
        for (int s = 0; s < (int) S_.size(); ++s) if (s != except && S_[s].in_model) own(S_[s]);
    }
    void own(Slot & S, Qwen35 * on = nullptr) {   // on: the model the slot is on (null: m_)
        Qwen35 & m = on ? *on : *m_;
        if (S.hb.p && S.ph != S.hb.as<float>())
            G9_CK(hipMemcpyAsync(S.hb.p, S.ph, S.pt.size() * m.h_width() * 4, hipMemcpyDeviceToDevice, m.stream()));
        S.ph = S.hb.as<float>(); S.in_model = false;
    }
    // the MTP head reads slot s's pairs up to the last `keep` (its KV rows; drafts only depend on them, never the text)
    // on: the model the slot is on (null: m_)
    void feed_pairs(int s, size_t keep, Qwen35 * on = nullptr) {
        Slot & S = S_[s];
        Qwen35 & m = on ? *on : *m_;
        const bool own_m = &m == m_.get();
        if (own_m) stash();   // the head's pass reuses the model's h rows on some models
        if (S.pt.size() <= keep) return;
        if (own_m) m.use_slot(s);
        own(S, &m);
        const size_t HW = m.h_width(), k = S.pt.size() - keep;
        // past NMAX pairs a call the head runs on the prefill's GEMMs: not while a prefill chunk is under way
        const size_t wide = own_m && in_chunk_ ? 0 : std::min<size_t>(HBC, m.pchunk());
        for (size_t i = 0; i < k;) {
            const size_t left = k - i, n = wide >= 32 && left >= 32 ? std::min(wide, left) : std::min<size_t>(Qwen35::NMAX, left);
            m.mtp(S.hb.as<float>() + i * HW, &S.pt[i], (int) n, m.n_past() - (int) S.pt.size() + 1 + (int) i, false);
            i += n;
        }
        for (size_t i = 0; i < keep; ++i)   // row by row: the ranges may overlap
            G9_CK(hipMemcpyAsync(S.hb.as<float>() + i * HW, S.hb.as<float>() + (k + i) * HW, HW * 4, hipMemcpyDeviceToDevice, m.stream()));
        S.pt.erase(S.pt.begin(), S.pt.begin() + k);
        S.mtp_n = S.cur.size() + 1 - S.pt.size();
    }

    // the next token of each slot of sl from its logits row (rows, B x n_vocab) and the top K of the rows (ki / kv [B][K]),
    // then emitted
    // h: the columns' MTP h rows, kept as pairs for the MTP head (null: MTP ends for these requests)
    void take(const std::vector<int> & sl, const float * rows, const std::vector<int32_t> & ki, const std::vector<float> & kv, int K, const float * h) {
        const int B = (int) sl.size(), V = m_->n_vocab();
        std::vector<int32_t> nt(B);
        for (int b = 0; b < B; ++b) {
            Slot & S = S_[sl[b]];
            const int k = S.mode == 1 ? 1 : S.smp->topk_needed();
            if (S.mode == 1) { nt[b] = constrain(S, ki[(size_t) b * K], rows + (size_t) b * V); S.smp->accept(nt[b]); }
            else if (k > 0) { nt[b] = constrain(S, S.smp->sample_topk(&ki[(size_t) b * K], &kv[(size_t) b * K], k), rows + (size_t) b * V); S.smp->accept(nt[b]); }
            else nt[b] = pick(S, rows + (size_t) b * V);
        }
        for (int b = 0; b < B; ++b) {
            Slot & S = S_[sl[b]];
            S.cur.push_back(S.y);
            if (S.learn) S.stack.observe_tokens(&S.y, 1);
            S.y = nt[b];
            if (S.bl_ok && h) {
                own(S);
                const size_t HW = m_->h_width();
                G9_CK(hipMemcpyAsync(S.hb.as<float>() + S.pt.size() * HW, h + b * HW, HW * 4, hipMemcpyDeviceToDevice, m_->stream()));
                S.pt.push_back(nt[b]);
                S.ctl.tok(nt[b]);
            } else { S.bl_ok = false; S.pt.clear(); S.in_model = false; }
            if (emit(S, nt[b], rows + (size_t) b * V) && (int) S.cur.size() + 1 >= n_ctx_) { S.job->out.finish = "length"; S.done = true; }
        }
    }

    // before n plain steps: room for their pairs, and the MTP rows written before host KV copies them
    void make_room(const std::vector<int> & sl, int n) {
        stash();
        if (sched_) for (int s : sl) {
            Slot & S = S_[s];
            if (!S.bl_ok) continue;
            m_->use_slot(s);
            if (S.pt.size() + n > (size_t) HBC || m_->rows_to_flush() <= n) feed_pairs(s, 1);
        }
    }
    // layer split, 2 .. 2 bmax_ active slots: two groups in flight (Qwen35::decode_batch_begin / _end): while the home
    // card finishes one group's step the far card starts the other's next one. Up to G9_PIPE_STEPS (16) steps a call, fewer
    // when a request waits for a slot; both groups are drained before it returns. Per column the arithmetic is
    // plain_step's. G9_SPLIT_PIPE=0: off (plain_step).
    bool pipe_step(const std::vector<int> & act) {
        Qwen35 & m = *m_;
        static const bool on = !getenv("G9_SPLIT_PIPE") || atoi(getenv("G9_SPLIT_PIPE")) != 0;
        static const int nmax = getenv("G9_PIPE_STEPS") ? std::max(1, atoi(getenv("G9_PIPE_STEPS"))) : 16;
        if (!on || !m.split() || act.size() < 2 || act.size() > 2 * (size_t) bmax_) return false;
        make_room(act, nmax);
        std::vector<int> grp[2];
        const size_t h = (act.size() + 1) / 2;
        grp[0].assign(act.begin(), act.begin() + h); grp[1].assign(act.begin() + h, act.end());
        int K[2] = {1, 1};
        bool live[2] = {false, false};
        auto begin = [&](int g) {
            std::vector<int32_t> tk;
            K[g] = 1;
            for (int s : grp[g]) { const Slot & S = S_[s]; tk.push_back(S.y); if (S.mode != 1) K[g] = std::max(K[g], S.smp->topk_needed()); }
            m.decode_batch_begin(g, grp[g].data(), tk.data(), (int) grp[g].size(), K[g]);
            live[g] = true;
        };
        begin(0); begin(1);
        for (int step = 1; live[0] || live[1]; ++step)
            for (int g = 0; g < 2; ++g) {
                if (!live[g]) continue;
                const int B = (int) grp[g].size();
                std::vector<int32_t> ki((size_t) B * K[g]);
                std::vector<float> kv((size_t) B * K[g]);
                const float * rows = m.decode_batch_end(g, ki.data(), kv.data());
                live[g] = false;
                take(grp[g], rows, ki, kv, K[g], sched_ ? m.h_pipe(g, 0) : nullptr);
                std::vector<int> keep;
                for (int s : grp[g]) if (!S_[s].done) keep.push_back(s);
                grp[g] = keep;
                bool more = !grp[g].empty() && step < nmax;
                if (more) { std::lock_guard<std::mutex> lk(qm_); more = q_.empty(); }
                if (more) begin(g);
            }
        return true;
    }

    // one plain decode step for the given slots (decode_batch in chunks of at most bmax_)
    void plain_step(const std::vector<int> & act) {
        if (!prof_ && pipe_step(act)) return;
        Qwen35 & m = *m_;
        const int V = m.n_vocab();
        for (size_t c0 = 0; c0 < act.size(); c0 += bmax_) {
            const int B = (int) std::min(act.size() - c0, (size_t) bmax_);
            std::vector<int> sl(act.begin() + c0, act.begin() + c0 + B);
            std::vector<int32_t> tk(B);
            for (int b = 0; b < B; ++b) tk[b] = S_[sl[b]].y;
            make_room(sl, 1);
            const auto c0t = clk::now();
            const float * rows;
            if (B == 1) { m.use_slot(sl[0]); rows = m.decode(tk[0]); }
            else rows = m.decode_batch(sl.data(), tk.data(), B);
            if (prof_) G9_CK(hipStreamSynchronize(m.stream()));
            const auto c1t = clk::now();
            // the next tokens: one top-k over all B rows (one sync), K = the most any slot needs (greedy: 1);
            // a sampler that needs the full logits picks on its own
            int K = 1;
            for (int b = 0; b < B; ++b) { const Slot & S = S_[sl[b]]; if (S.mode != 1) K = std::max(K, S.smp->topk_needed()); }
            std::vector<int32_t> ki((size_t) B * K);
            std::vector<float> kv((size_t) B * K);
            m.topk_rows(rows, V, B, K, ki.data(), kv.data());
            take(sl, rows, ki, kv, K, sched_ ? m.h_dec(0) : nullptr);
            const auto c2t = clk::now();
            if (prof_) {
                const auto c3t = clk::now();
                auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
                ++pf_steps_; pf_cols_ += B; pf_dec_ += ms(c0t, c1t); pf_pick_ += ms(c1t, c2t); pf_emit_ += ms(c2t, c3t);
            }
        }
    }

    std::vector<int> decoding() const {
        std::vector<int> a;
        for (int s = 0; s < (int) S_.size(); ++s) if (S_[s].job && S_[s].ready && !S_[s].done) a.push_back(s);
        return a;
    }
    void fail(int s, const char * what) {
        Slot & S = S_[s];
        S.done = true; S.bl_ok = false; S.in_model = false; S.pt.clear();
        if (S.job->gone() && !S.ready) {   // stopped while it was read: cur is still what the slot shared with the prompt (read())
            S.job->cancel = true; S.job->out.finish = "cancelled"; S.mtp_n = std::min(S.mtp_n, S.cur.size()); S.t1 = clk::now();
            if (S.kept > S.cur.size() && S.kept < S.job->T.size()) {   // G9_READ_KEEP: the slot holds what was read (dirty: the next read restores it)
                S.cur.assign(S.job->T.begin(), S.job->T.begin() + S.kept);
                S.mtp_n = mtp_d_ > 0 ? S.kept : 0;
            }
            return;
        }
        S.job->err = what; S.cur.clear(); S.prompt_n = 0; S.mtp_n = 0;
    }

    // what the decoding slots act do next, mt of them able to use MTP: one batched plain step, MTP cycles in turn, or (2
    // slots) one MTP cycle together, by the measured tokens a ms of each
    bool reader_batch_logged_ = false;
    enum Round { PLAIN, TURNS, PAIR };
    Round next_round(const std::vector<int> & act, const std::vector<int> & mt) {
        if (mt.empty()) return PLAIN;
        if (act.size() == 1) return TURNS;
        if (!sched_) return PLAIN;
        const size_t B = act.size();
        const int h = rd_slot_ >= 0;
        // A cold slot normally forces four serial MTP probes for every writer.
        // While the Qwen4 reader shares the card, batch crowded rounds instead.
        if (h && mc_.qwen.qwen4 && mt.size() >= 4) {
            if (!reader_batch_logged_) {
                fprintf(stderr, "g9-server: Qwen4 batching %zu writers beside the prompt reader\n", B);
                reader_batch_logged_ = true;
            }
            return PLAIN;
        }
        const std::vector<double> & pl_ms = pl_ms_[h];
        const std::vector<int> & pl_n = pl_n_[h];
        const bool pair = can_pair(act, mt);
        double ms = 0, tok = 0;
        for (int s : mt) { const Slot & S = S_[s]; if (S.mt_n[h] < 4) return TURNS; ms += S.mt_ms[h]; tok += S.mt_tok[h]; }
        if (pl_n[B] < 4) return PLAIN;
        // how many drafts hold varies a lot from pass to pass: 4 of them misjudge PAIR by 10 % and more, and then it was not tried
        // again for seconds. 24 first; while another kind leads by less than a quarter, 8 of 128 rounds stay PAIR (G9_PAIR_TRY=0: 4, none)
        static const bool try_ = !getenv("G9_PAIR_TRY") || atoi(getenv("G9_PAIR_TRY")) != 0;
        if (pair && pr_n_[h][B] < (try_ ? 24 : 4)) return PAIR;
        if (const size_t r = B - mt.size()) { ms += pl_n[r] ? pl_ms[r] : pl_ms[B]; tok += (double) r; }
        const double v[3] = {B / pl_ms[B], tok / ms, pair && pr_ms_[h][B] > 0 ? pr_tok_[h][B] / pr_ms_[h][B] : 0.0};
        const Round best = v[PAIR] > v[PLAIN] && v[PAIR] > v[TURNS] ? PAIR : v[TURNS] > v[PLAIN] ? TURNS : PLAIN;
        const unsigned k = ++rounds_ % 768;   // now and then the others, so their times stay current
        if (try_ && pair && best != PAIR && k % 128 >= 120 && v[PAIR] * 1.25 > v[best]) return PAIR;
        if (k % 256 < 4) { const Round o = (Round) (k / 256); if (o != PAIR || pair) return o; }
        return best;
    }
    // one round: a token or an MTP cycle for each slot of act
    void decode_round(const std::vector<int> & act) {
        const int h = rd_slot_ >= 0;
        std::vector<int> mt, pl;
        for (int s : act) (S_[s].mode != 0 && S_[s].bl_ok ? mt : pl).push_back(s);
        auto run = [&](const std::vector<int> & sl, auto f) {
            try { f(); }
            catch (const std::exception & e) { m_->drop_n(); for (int s : sl) fail(s, e.what()); }
        };
        auto mean = [](double & v, double x, int n) { v += (x - v) / std::min(n, 16); };
        auto plain = [&](const std::vector<int> & sl) {
            const size_t B = sl.size();
            auto held = [&] { size_t n = 0; for (int s : sl) n += S_[s].cur.size(); return n; };
            const size_t n0 = held();
            const auto t0 = clk::now();
            run(sl, [&] { plain_step(sl); });
            const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            const size_t n1 = held();
            if (n1 > n0) mean(pl_ms_[h][B], ms * B / (n1 - n0), ++pl_n_[h][B]);   // a layer split's call runs several steps
        };
        const Round what = next_round(act, mt);
        sw_.begin();
        if (what == PLAIN) plain(act);
        else if (what == PAIR) {
            const size_t B = act.size();
            auto held = [&] { size_t n = 0; for (int s : act) n += S_[s].cur.size(); return n; };
            bool timed = true;
            for (int s : act) if ((int) S_[s].pt.size() > Qwen35::NMAX) timed = false;
            const size_t n0 = held();
            const auto t0 = clk::now();
            run(act, [&] { mtp_pair(act); });
            const size_t n1 = held();
            if (timed && n1 > n0) {
                ++pr_n_[h][B];
                mean(pr_ms_[h][B], std::chrono::duration<double, std::milli>(clk::now() - t0).count(), pr_n_[h][B]);
                static const int win = getenv("G9_PAIR_TRY") && atoi(getenv("G9_PAIR_TRY")) == 0 ? 16 : 48;
                pr_tok_[h][B] += ((double) (n1 - n0) - pr_tok_[h][B]) / std::min(pr_n_[h][B], win);
            }
        }
        else {
            for (int s : mt) {
                Slot & S = S_[s];
                const bool timed = (int) S.pt.size() <= Qwen35::NMAX;   // not one that first feeds the head
                const size_t n0 = S.cur.size();
                stash(s);
                const auto t0 = clk::now();
                run({s}, [&] { mtp_cycle(s); });
                if (timed && S.cur.size() > n0) {
                    ++S.mt_n[h];
                    mean(S.mt_ms[h], std::chrono::duration<double, std::milli>(clk::now() - t0).count(), S.mt_n[h]);
                    mean(S.mt_tok[h], (double) (S.cur.size() - n0), S.mt_n[h]);
                }
            }
            if (!pl.empty()) plain(pl);
        }
        sw_.end([&] { return "decode round of " + std::to_string(act.size()) + " slots, " + (what == PLAIN ? "plain" : what == PAIR ? "MTP together" : "MTP in turns") +
                             ", reader " + (h ? "busy" : "idle"); });
        for (int s : act) if (S_[s].job && S_[s].done) finish(s);
    }

    // waiting requests into idle slots
    void admit() {
        std::lock_guard<std::mutex> lk(qm_);
        while (!q_.empty()) {
            if (q_.front()->gone()) {   // its client left while it waited: it takes no slot from a chat
                q_.front()->out.finish = "cancelled";
                fprintf(stderr, "g9-server: a waiting request was dropped: its client has left\n");
                publish(*q_.front(), "", true);
                q_.pop_front();
                continue;
            }
            int best = -1; size_t bl = 0;
            const auto & T = q_.front()->T;
            for (int s = 0; s < (int) S_.size(); ++s) {
                if (S_[s].job) continue;
                size_t L = 0;   // the tokens s would really reuse: its live state, else its longest checkpoint. A new chat that
                const auto & c = S_[s].cur;   // shares only a system prompt reuses nothing anywhere: the least recently used slot
                while (L < c.size() && L < T.size() && c[L] == T[L]) ++L;
                if (L < c.size() || L >= T.size()) L = S_[s].ck->longest({T.begin(), T.begin() + std::min(L, T.size() - 1)});
                if (best < 0 || L > bl || (L == bl && S_[s].used < S_[best].used)) { best = s; bl = L; }
            }
            if (best < 0) break;
            Slot & S = S_[best];
            S.need = T.size() - bl;
            if (S.need >= 4096) {   // a long read: where the prompt stops being one of the chats the slots hold
                size_t at = 0; int w = -1;
                for (int s = 0; s < (int) S_.size(); ++s) {
                    if (s == rd_slot_ && rd_skip_) continue;   // the reader thread may be assigning its cur
                    const auto & c = S_[s].cur; size_t L = 0;
                    while (L < c.size() && L < T.size() && c[L] == T[L]) ++L;
                    if (c.size() >= 4096 && L < c.size() && (w < 0 || L > at)) { w = s; at = L; }
                }
                if (w >= 0) fprintf(stderr, "g9-server: slot %d reads %zu of %zu tokens: the prompt differs from slot %d's chat (%zu tokens) from token %zu on\n",
                                    best, S.need, T.size(), w, S_[w].cur.size(), at);
            }
            S.ready = S.reading = S.done = false; S.skips = 0;
            S.job = q_.front(); q_.pop_front();
        }
    }
    // the waiting prompt with the least left to read, under `limit` tokens (one passed over 8 times goes first); -1: none
    int next_prompt(size_t limit) {
        int best = -1; bool old = false;
        for (int s = 0; s < (int) S_.size(); ++s) {
            const Slot & S = S_[s];
            if (!S.job || S.ready || S.reading || S.need >= limit) continue;
            const bool o = S.skips >= 8;
            if (best < 0 || (o && !old) || (o == old && S.need < S_[best].need)) { best = s; old = o; }
        }
        for (int s = 0; best >= 0 && s < (int) S_.size(); ++s) if (s != best && S_[s].job && !S_[s].ready && !S_[s].reading) ++S_[s].skips;
        return best;
    }
    void read_prompt(int s) {
        Slot & S = S_[s];
        S.reading = true; S.over = 0;
        g_pf.begin(pf_off_ + s, (int) S.need, (int) (S.job->T.size() - S.need));
        try { start(s); }
        catch (const std::exception & e) { m_->drop_n(); fail(s, e.what()); }
        g_pf.end(pf_off_ + s);
        S.reading = false; S.ready = true;
        if (S.done) finish(s);
    }
    // the decoding slots get their share of the time since mark_ (the prefill's), called while a prefill runs or just after
    void pay() {
        std::vector<int> act = decoding();
        if (act.empty()) { mark_ = clk::now(); owed_ = 0; return; }
        G9_CK(hipStreamSynchronize(m_->stream()));
        auto ms = [](clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); };
        owed_ += ms(mark_) * share_ / (1 - share_);
        while (owed_ > 0 && !act.empty()) {
            const auto t0 = clk::now();
            decode_round(act);
            owed_ -= ms(t0);
            act = decoding();
        }
        mark_ = clk::now();
    }
    // from inside a prefill (Qwen35::yield_fn)
    void breathe(bool in_chunk) {
        Qwen35 & m = *m_;
        const int s = m.slot();
        if (in_chunk) { in_chunk_ = true; pay(); in_chunk_ = false; }
        else {
            pay();
            admit();
            m.use_slot(s);
            const size_t left = S_[s].job->T.size() - std::min(S_[s].job->T.size(), (size_t) m.n_past());
            // G9_READ_BOUND (default 1; 0: no bound): a long prompt is not held up for ever by shorter ones (read_order.h)
            static const bool bound = !getenv("G9_READ_BOUND") || atoi(getenv("G9_READ_BOUND")) != 0;
            const size_t under = bound ? read_first_under(left, S_[s].need, S_[s].over, (size_t) std::max(1, m.pchunk())) : left;
            const int p = next_prompt(under);
            if (p >= 0) {
                const size_t n = S_[p].need;
                read_prompt(p);
                S_[s].over += n + S_[p].over;
                pay();
            }
        }
        m.use_slot(s);
    }

    // ---- the reader (G9_OVERLAP=0: off): a second Qwen35 on the same weights with its own stream and buffers. It reads one
    // prompt at a time while this thread decodes the other slots: prefill is bound by compute, decode by memory bandwidth,
    // so together they do more than in turns. While others decode its kernels stay on G9_READ_CUS CUs (they would starve
    // decode's small ones), else they get the whole card. The chunks, so the arithmetic, are the same either way.
    void open_reader(QwenOptions o) {
        rd_cus_ = getenv("G9_READ_CUS") ? std::max(8, atoi(getenv("G9_READ_CUS"))) : 40;
        if (!sched_ || S_.size() < 2 || m_->split() || m_->tsplit() || m_->pchunk() <= 0) return;
        // Qwen3.8-27B: measured no gain in total (the reply slows as much as the reading speeds up): opt-in
        if (getenv("G9_OVERLAP") ? atoi(getenv("G9_OVERLAP")) == 0 : !mc_.qwen.qwen4) return;
        const size_t need = m_->reader_bytes(), fr = device_free_bytes();
        // what decode still allocates after the warm-up is small (commit tables, a yield's buffers)
        static const size_t spare = (size_t) (getenv("G9_READER_SPARE_MB") ? std::max(0, atoi(getenv("G9_READER_SPARE_MB"))) : 384) << 20;
        rd_fr_ = fr;
        if (fr < need + spare + vision_vram) {
            fprintf(stderr, "g9-server: prompts are read in turns with decode (a reader beside it needs %.1f GB of VRAM, %.1f GB free)\n", (need + spare + vision_vram) / 1e9, fr / 1e9);
            return;
        }
        o.share = m_.get(); o.reader = true; o.n_slots = 1; o.prefill_chunk = m_->pchunk();
        try { rd_ = std::make_unique<Qwen35>(f_, mc_.qwen, o); }
        catch (const std::exception & e) { fprintf(stderr, "g9-server: prompts are read in turns with decode (no reader beside it: %s)\n", e.what()); rd_.reset(); return; }
        if (rd_->pchunk() != m_->pchunk()) {   // other chunks would be other arithmetic
            fprintf(stderr, "g9-server: prompts are read in turns with decode (the reader's chunk would be %d tokens, not %d)\n", rd_->pchunk(), m_->pchunk());
            rd_.reset(); return;
        }
        rd_->set_cus(rd_cus_);
        rd_->card_shared = true;   // never a kernel that needs more blocks resident than its CUs hold
        rd_->yield_fn = [this](bool in_chunk) { if (!in_chunk) gone_edge(rd_slot_, *rd_); };
        rd_->chunk_done = [this] { mark_read(rd_slot_, rd_->n_past()); g_pf.mark(pf_off_ + rd_slot_, rd_->n_past()); };
        rd_->yield_want = [this] {   // between two layers
            gone_mid(rd_slot_);
            rd_pace_.wait();
            rd_->set_cus(rd_share_ ? rd_cus_ : 0);
            rd_pace_.mark(rd_->stream());
            rd_left_ = rd_total_ - std::min(rd_total_, (size_t) rd_->n_past());
            return false;
        };
        int dev = 0;
        G9_CK(hipGetDevice(&dev));
        rth_ = std::thread([this, dev] {
            G9_CK(hipSetDevice(dev));
            for (;;) {
                int s;
                {
                    std::unique_lock<std::mutex> lk(rmu_);
                    rcv_.wait(lk, [&] { return rstop_ || rd_go_; });
                    if (rstop_) return;
                    rd_go_ = false; s = rd_slot_;
                }
                rd_err_.clear(); rd_row_ = nullptr;
                try { rd_row_ = read(s, *rd_); }
                catch (const std::exception & e) { rd_->drop_n(); rd_err_ = e.what()[0] ? e.what() : "prefill failed"; }
                rd_->set_cus(rd_cus_);
                G9_CK(hipStreamSynchronize(rd_->stream()));
                g_pf.end(pf_off_ + s);   // the reader finished this prompt (ok or failed)
                if (rd_fr_) { fprintf(stderr, "g9-server: the reader holds %.2f GB of VRAM after its first prompt, %.2f GB free\n", (rd_fr_ - std::min(rd_fr_, device_free_bytes())) / 1e9, device_free_bytes() / 1e9); rd_fr_ = 0; }
                { std::lock_guard<std::mutex> lk(qm_); rd_done_ = true; }
                qcv_.notify_one();
            }
        });
        fprintf(stderr, "g9-server: prompts are read beside decode, on %d CUs while other slots write (G9_OVERLAP=0: in turns)\n", rd_cus_);
    }
    void lend(int s) {
        sw_.begin();
        Slot & S = S_[s];
        stash();
        m_->use_slot(s ? 0 : 1);
        G9_CK(hipStreamSynchronize(m_->stream()));
        m_->lend(s, *rd_);
        S.reading = true;
        rd_total_ = S.job->T.size(); rd_left_ = S.need;
        rd_slot_ = s;
        g_pf.begin(pf_off_ + s, (int) S.need, (int) (S.job->T.size() - S.need));   // the gauges while the reader works
        { std::lock_guard<std::mutex> lk(rmu_); rd_go_ = true; }
        rcv_.notify_one();
        sw_.end([] { return "handing a prompt to the reader"; });
    }
    void collect() {
        sw_.begin();
        const int s = rd_slot_;
        Slot & S = S_[s];
        { std::lock_guard<std::mutex> lk(qm_); rd_done_ = false; }
        G9_CK(hipStreamSynchronize(m_->stream()));
        m_->use_slot(s ? 0 : 1);
        m_->take_back(s, *rd_);
        rd_slot_ = -1;
        try {
            if (!rd_err_.empty()) throw std::runtime_error(rd_err_);
            first(s, rd_row_);
        } catch (const std::exception & e) { fail(s, e.what()); }
        S.reading = false; S.ready = true;
        sw_.end([] { return "taking a prompt back from the reader"; });
        if (S.done) finish(s);
    }

    void loop() {
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(qm_);
                auto busy = [&] { for (auto & S : S_) if (S.job) return true; return false; };
                qcv_.wait(lk, [&] { return stop_ || !q_.empty() || busy(); });
                if (stop_) return;
            }
            admit();
            if (rd_slot_ >= 0) {
                bool d;
                { std::lock_guard<std::mutex> lk(qm_); d = rd_done_; }
                if (d) collect();
            }
            if (rd_) {
                if (rd_slot_ < 0) {
                    const int p = next_prompt(SIZE_MAX);
                    if (p >= 0 && S_[p].need >= RD_MIN) { rd_share_ = !decoding().empty(); lend(p); }
                    else if (p >= 0) { mark_ = clk::now(); read_prompt(p); continue; }
                } else if (const int p = next_prompt(rd_left_ / RD_JUMP); p >= 0) {   // a much shorter one meanwhile, in turns with decode
                    rd_share_ = m_->card_shared = true;
                    mark_ = clk::now(); read_prompt(p); pay();
                    continue;
                }
                const std::vector<int> act = decoding();
                rd_share_ = !act.empty();
                m_->card_shared = rd_slot_ >= 0;
                if (!act.empty()) decode_round(act);
                else if (rd_slot_ >= 0) {
                    std::unique_lock<std::mutex> lk(qm_);
                    const size_t n = q_.size();
                    qcv_.wait(lk, [&] { return stop_ || rd_done_ || q_.size() > n; });
                    if (stop_) return;
                }
                continue;
            }
            if (!sched_) {   // every waiting prompt, then one step
                for (int p; (p = next_prompt(SIZE_MAX)) >= 0;) read_prompt(p);
            } else {
                const int p = next_prompt(SIZE_MAX);
                if (p >= 0) { mark_ = clk::now(); read_prompt(p); pay(); continue; }
                owed_ = 0;
            }
            const std::vector<int> act = decoding();
            if (!act.empty()) decode_round(act);
        }
    }

    GGUFFile f_;
    ModelConfig mc_;
    std::unique_ptr<Qwen35> m_;
    std::shared_ptr<RepoNgramIndex> repo_idx_;
    std::vector<Slot> S_;
    std::unique_ptr<ConvArchive> arch_;   // chat resume (G9_CHAT_RESUME_MB), else none
    std::unique_ptr<BaseCache> base_;     // --base-cache, else none
    int mtp_d_, n_ctx_, bmax_;
    uint64_t tick_ = 0;
    // ---- scheduler
    static constexpr int HBC = 512;        // pairs a slot keeps for the MTP head before it must read them
    const bool sched_ = !getenv("G9_SLOT_SCHED") || atoi(getenv("G9_SLOT_SCHED")) != 0;
    // the decoding slots' share of the GPU time while a prompt is read
    const double share_ = std::min(0.95, std::max(0.0, getenv("G9_DECODE_SHARE") ? atof(getenv("G9_DECODE_SHARE")) : 0.5));
    bool in_chunk_ = false;                // inside a prefill chunk (no prefill-sized work)
    double owed_ = 0;                      // decode time owed for prefill time spent, ms
    clk::time_point mark_;
    std::vector<double> pl_ms_[2];         // plain steps of B slots (alone, beside the reader): running mean time, steps timed
    std::vector<int> pl_n_[2];
    std::vector<double> pr_ms_[2], pr_tok_[2];   // batched MTP verify of B slots together (2 .. bmax_)
    std::vector<int> pr_n_[2];
    unsigned rounds_ = 0;
    SlowWatch sw_;
    // ---- the reader
    static constexpr size_t RD_JUMP = 16;  // a prompt this many times shorter than what the reader has left does not wait for it
    static constexpr size_t RD_MIN = 64;   // tokens left to read from which a prompt goes to it
    std::unique_ptr<Qwen35> rd_;           // null: prompts are read in turns with decode
    std::thread rth_;
    std::mutex rmu_, arch_mu_;             // rmu_: rd_go_, rstop_
    std::condition_variable rcv_;
    bool rd_go_ = false, rstop_ = false, rd_done_ = false;   // rd_done_: under qm_
    int rd_slot_ = -1, rd_cus_ = 40;       // the slot lent to it (-1: idle)
    // G9_RD_SKIP (default 1): admit()'s log of where a long prompt leaves a slot's chat skips the slot lent to the reader,
    // whose cur the reader thread assigns meanwhile (a read of a vector being reallocated). 0: as 2.1.2
    const bool rd_skip_ = !getenv("G9_RD_SKIP") || atoi(getenv("G9_RD_SKIP")) != 0;
    // the client of slot s's request has left: stop reading (read_prompt / the reader catch it, fail() keeps what is valid)
    void gone_check(int s) const {
        if (s >= 0 && S_[s].job && S_[s].job->gone()) throw std::runtime_error("client gone");
    }
    // G9_READ_KEEP (default 1): a prompt read whose client left stops at the start of its next chunk, not between two layers,
    // and keeps what it read: a checkpoint of those tokens, and the slot holds them (fail()), so a retry of the same prompt
    // reads only the rest. 2.1.2 threw that work away: a prompt that takes longer to read than the client waits was read
    // from its start on every retry, and never finished (issue 35's loop). It costs at most one chunk's read after the
    // client left. 0: stop between two layers, keep nothing (2.1.2).
    const bool keep_read_ = !getenv("G9_READ_KEEP") || atoi(getenv("G9_READ_KEEP")) != 0;
    void gone_mid(int s) const { if (!keep_read_) gone_check(s); }   // between two layers of a chunk
    void gone_edge(int s, Qwen35 & m) {                               // at a chunk's start: every earlier chunk done, nothing of this one
        if (s < 0 || !S_[s].job || !S_[s].job->gone()) return;
        Slot & S = S_[s];
        const std::vector<int32_t> & T = S.job->T;
        const size_t n = (size_t) std::max(0, m.n_past());
        if (keep_read_ && S.job->r.imgs.empty() && n > S.cur.size() && n + 1 < T.size()) {
            m.prepare_checkpoint();
            S.ck->save(std::vector<int32_t>(T.begin(), T.begin() + n), m.stream());
            G9_CK(hipStreamSynchronize(m.stream()));
            S.kept = n;
            fprintf(stderr, "g9-server: slot %d: the client left while its prompt was read: the %zu tokens read so far are kept\n", s, n);
        }
        throw std::runtime_error("client gone");
    }
    void mark_read(int s, int pos) {   // GET /slots: after each chunk of the prompt
        if (s >= 0) live_[s].n_prompt_processed.store(std::max(0, pos - live_[s].n_prompt_cache.load(std::memory_order_relaxed)), std::memory_order_relaxed);
    }
    const float * rd_row_ = nullptr;
    std::string rd_err_;
    size_t rd_total_ = 0;
    std::atomic<size_t> rd_left_{0};
    size_t rd_fr_ = 0;                     // VRAM free before the reader was made (0 once its use has been logged)
    std::atomic<bool> rd_share_{false};    // other slots decode: it keeps to rd_cus_
    // The reader queues at most two layers ahead of the card. Expert rows grouped on the card (G9_MOE_DEV) need no readback a
    // layer, so without this a whole chunk was queued at once: a slot that began to write just after it waited behind up to
    // a chunk's work on every CU (pauses of 0.3 to 1.3 s with 4 slots), and set_cus came too late for it.
    struct ReadPace {
        hipEvent_t ev[2] = {};
        bool set[2] = {};
        unsigned k = 0;
        void wait() { if (set[k & 1]) G9_CK(hipEventSynchronize(ev[k & 1])); }   // the mark of two layers ago
        void mark(hipStream_t st) {
            const unsigned i = k & 1;
            if (!ev[i]) G9_CK(hipEventCreateWithFlags(&ev[i], hipEventDisableTiming));
            G9_CK(hipEventRecord(ev[i], st));
            set[i] = true; ++k;
        }
        ~ReadPace() { for (hipEvent_t e : ev) if (e) (void) hipEventDestroy(e); }
    } rd_pace_;                            // the reader's thread only
    const bool prof_ = getenv("G9_SRV_PROF") != nullptr;   // step profile in the request log (syncs after decode)
    // G9_SRV_PROF, MTP cycles: [0] the head's and lookups it confirmed, [1] lookup runs; time by part: the lookup, the head's
    // passes (with the pairs it was behind), the verify (synced), the rest
    struct MtpProf {
        long n = 0, cols = 0; double t[4] = {};
        static double ms(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }
        void add(int c, double lookup, double head, double verify, double rest) { ++n; cols += c; t[0] += lookup; t[1] += head; t[2] += verify; t[3] += rest; }
    } pf_mtp_[2];
    clk::time_point verified() { if (prof_) G9_CK(hipStreamSynchronize(m_->stream())); return clk::now(); }
    int pf_steps_ = 0, pf_cols_ = 0;
    double pf_dec_ = 0, pf_pick_ = 0, pf_emit_ = 0;
    int pf_off_ = 0;                       // this engine's first slot in /metrics (--cards: an Engine a card)
    Q4TreeEnv q4_tree_env_ = Q4TreeEnv::from_env();   // Wave 26 Track F: G9_Q4_TREE=1 (default 0)
    bool q4_hybrid_tree_ = q4_tree_env_.enabled && (!getenv("G9_Q4_HYBRID_TREE") || atoi(getenv("G9_Q4_HYBRID_TREE")) != 0);
    std::mutex qm_;
    std::condition_variable qcv_;
    std::deque<std::shared_ptr<Job>> q_;
    bool stop_ = false;
    std::thread th_;
    std::unique_ptr<LiveSlot[]> live_;
    int dev_ = 0;
public:
    json slots_json(int id_offset = 0) const override {
        json arr = json::array();
        const int ns = (int) S_.size();
        for (int s = 0; s < ns; ++s) {
            const auto & ls = live_[s];
            const bool proc = ls.processing.load(std::memory_order_acquire);
            const int pt = ls.n_prompt_tokens.load(std::memory_order_relaxed);
            const int pc = ls.n_prompt_cache.load(std::memory_order_relaxed);
            const int pp = ls.n_prompt_processed.load(std::memory_order_relaxed);
            const int nd = ls.n_decoded.load(std::memory_order_relaxed);
            const int mt = ls.max_tokens.load(std::memory_order_relaxed);
            const int rem = (proc && mt > 0) ? std::max(0, mt - nd) : -1;
            arr.push_back(json{
                {"id", id_offset + s},
                {"id_task", proc ? ls.id_task.load(std::memory_order_relaxed) : 0},
                {"n_ctx", ls.n_ctx.load(std::memory_order_relaxed)},
                {"speculative", ls.speculative.load(std::memory_order_relaxed)},
                {"is_processing", proc},
                {"n_prompt_tokens", proc ? pt : 0},
                {"n_prompt_tokens_cache", pc},
                {"n_prompt_tokens_processed", proc ? pp : 0},
                {"params", {{"n_predict", mt}}},
                {"next_token", json::array({json{{"n_decoded", proc ? nd : 0}, {"n_remain", rem}}})},
            });
        }
        return arr;
    }
};

static std::string card_list(const std::vector<int> & devs) {   // "0,1"
    std::string s;
    for (int d : devs) s += (s.empty() ? "" : ",") + std::to_string(d);
    return s;
}

// The split variables while replicas over several cards are sized and made, one after the other: use() gives them one replica's cards,
// and they are what the user set again when this goes. The fit check and the model constructors read them, nothing after that does.
// "" is no split everywhere. They are set to that instead of being taken out, and all of them at once, before the first replica: the
// threads of a replica that is already made may call getenv, and must not see glibc's array of variables move.
class SplitEnv {
public:
    SplitEnv() {
        for (int i = 0; i < N; ++i) {
            const char * e = getenv(VARS[i]);
            had_[i] = e != nullptr;
            if (e) old_[i] = e;
            setenv(VARS[i], "", 1);
        }
    }
    ~SplitEnv() { for (int i = 0; i < N; ++i) if (had_[i]) setenv(VARS[i], old_[i].c_str(), 1); else unsetenv(VARS[i]); }
    SplitEnv(const SplitEnv &) = delete;
    SplitEnv & operator=(const SplitEnv &) = delete;
    void use(const char * var, const std::vector<int> & devs) {   // var null: one card, no split
        for (const char * v : VARS) setenv(v, var && !strcmp(v, var) ? card_list(devs).c_str() : "", 1);
    }
    static const char * set() {   // a split variable that is set, else null
        for (const char * v : VARS) if (const char * e = getenv(v); e && *e) return v;
        return nullptr;
    }
private:
    static constexpr int N = 3;
    static constexpr const char * VARS[N] = {"G9_SPLIT", "G9_TSPLIT", "G9_RSPLIT"};
    bool had_[N] = {};
    std::string old_[N];
};

// The replicas of --cards: a group of cards each, and the variable that splits the model over a group (null: one card each)
struct Replicas {
    std::vector<std::vector<int>> groups;
    const char * var = nullptr, * kind = "one card";
    bool multi() const { return var != nullptr; }
    // a group's variable: NemoChonk takes a list of one card too, the others run on the current card then
    const char * var_of(size_t i, Arch a) const { return groups[i].size() > 1 || a == Arch::NEMOCHONK ? var : nullptr; }
    std::vector<int> all() const {
        std::vector<int> r;
        for (const auto & g : groups) r.insert(r.end(), g.begin(), g.end());
        return r;
    }
};

// the cards the model runs on under the split variables; none: the current one
static std::vector<int> split_cards(Arch a) {
    const auto set = [](const char * v) { const char * e = getenv(v); return e && *e ? e : nullptr; };
    if (a == Arch::NEMOCHONK) {
        int nd = 0;
        G9_CK(hipGetDeviceCount(&nd));
        return fit_nemo_devs(nd);
    }
    if (a == Arch::NEMOTRON) {
        if (const char * e = set("G9_RSPLIT")) return parse_card_list("G9_RSPLIT", e, 0, true);
        if (const char * e = set("G9_SPLIT")) return parse_pipeline_spec(e, 0, true).devs;
        return {};
    }
    if (a == Arch::GEMMA4) {
        if (const char * e = set("G9_RSPLIT")) return parse_card_list("G9_RSPLIT", e, 0, true);
        return {};
    }
    if (a != Arch::QWEN35 && a != Arch::GLIMMER) return {};
    if (const char * e = set("G9_TSPLIT")) return parse_card_list("G9_TSPLIT", e, 0, true);
    if (a == Arch::GLIMMER) return {};
    if (const char * e = set("G9_RSPLIT")) return parse_card_list("G9_RSPLIT", e, 0, true);
    if (const char * e = set("G9_SPLIT")) return parse_pipeline_spec(e, 0, true).devs;
    return {};
}

// --cards A,B (or G9_CARDS): the whole model on each card, an engine a card with its share of the slots, and this router in
// front. A request runs on one card from start to end, so its reply is that card's reply. It goes to the card where it
// is expected to finish first: the tokens left to read there (a card that ran this conversation's last turn keeps it), plus a charge
// for every request the card already runs, plus a large one when all its slots are taken.
// --cards 'A,B;C,D': the same with a group of cards for each card, the model split over the group's.
class Cards : public GenEngine {
public:
    // makes the engine of replica i; base: its first slot in /metrics
    using Make = std::function<std::unique_ptr<GenEngine>(size_t i, int base)>;
    // per: slots a replica; env: with groups of several cards, else null
    Cards(const std::string & path, const Replicas & rep, Arch arch, int n_ctx, int per, SplitEnv * env, const Make & make)
        : rep_(rep), per_(per), n_ctx_(n_ctx) {
        tx = std::make_unique<Text>(path);
        const int n = (int) rep.groups.size();
        chat_resume_mb /= n;
        base_mb /= n; base_disk_mb /= n; base_per_card = n > 1;
        for (int i = 0; i < n; ++i) {
            const std::vector<int> & g = rep.groups[i];
            if (rep.multi()) {
                fprintf(stderr, "g9-server: replica %d of %d: card%s %s%s%s, %d slot%s\n", i, n, g.size() > 1 ? "s" : "", card_list(g).c_str(),
                        g.size() > 1 ? ", " : "", g.size() > 1 ? rep.kind : "", per, per > 1 ? "s" : "");
                env->use(rep.var_of(i, arch), g);
            } else fprintf(stderr, "g9-server: card %d: the whole model, %d slots\n", g[0], per);
            G9_CK(hipSetDevice(g[0]));
            C_.emplace_back();
            C_.back().e = make(i, per * i);
        }
        G9_CK(hipSetDevice(rep.groups[0][0]));
    }
    int n_slots() const override { return per_ * (int) C_.size(); }
    int n_embd() const override { return C_[0].e->n_embd(); }
    bool kv_host() const override { return C_[0].e->kv_host(); }
    json slots_json(int id_offset = 0) const override {
        json arr = json::array();
        int off = id_offset;
        for (size_t i = 0; i < C_.size(); ++i) {
            json one = C_[i].e->slots_json(off);
            if (rep_.multi()) {
                if (one.empty()) {   // NemoChonk's engine keeps no counters
                    std::lock_guard<std::mutex> lk(mu_);
                    one.push_back(json{{"id", off}, {"n_ctx", n_ctx_}, {"is_processing", C_[i].run > 0}});
                }
                for (auto & item : one) { item["replica"] = i; item["cards"] = rep_.groups[i]; }
            }
            for (auto & item : one) arr.push_back(std::move(item));
            off += C_[i].e->n_slots();
        }
        return arr;
    }
    json replicas_json() const override {
        json arr = json::array();
        if (rep_.multi())
            for (size_t i = 0; i < C_.size(); ++i)
                arr.push_back(json{{"id", i}, {"cards", rep_.groups[i]}, {"split", rep_.groups[i].size() > 1 ? rep_.kind : "one card"}, {"slots", per_}});
        return arr;
    }
    GenOut generate(const std::vector<int32_t> & T, const GenReq & r, const std::function<bool(const std::string &, bool)> & on_text) override {
        int c;
        {
            std::lock_guard<std::mutex> lk(mu_);
            c = route(T);
            ++C_[c].run;
            auto & h = C_[c].hist;   // an earlier turn of this conversation is replaced
            for (size_t i = 0; i < h.size();) if (extends(T, h[i])) h.erase(h.begin() + i); else ++i;
            h.push_back(T);
            while ((int) h.size() > std::max(1, per_)) h.pop_front();
        }
        struct Done {
            Cards & o; int c, dev = 0;
            Done(Cards & o_, int c_) : o(o_), c(c_) { (void) hipGetDevice(&dev); }
            ~Done() {
                (void) hipSetDevice(dev);   // an engine that runs in this HTTP thread leaves its own card current, and the thread serves /metrics too
                std::lock_guard<std::mutex> lk(o.mu_);
                --o.C_[c].run;
            }
        } done(*this, c);
        return C_[c].e->generate(T, r, on_text);
    }

private:
    struct Card { int run = 0; std::unique_ptr<GenEngine> e; std::deque<std::vector<int32_t>> hist; };
    // T continues (or repeats, up to a tenth of it) the prompt P. The state is recurrent: a shorter shared start reuses nothing
    static bool extends(const std::vector<int32_t> & T, const std::vector<int32_t> & P) {
        size_t L = 0;
        while (L < P.size() && L < T.size() && P[L] == T[L]) ++L;
        return L * 10 >= P.size() * 9;
    }
    int route(const std::vector<int32_t> & T) {
        // tokens: a request beside another costs both about as long as reading this many more
        static const double share = getenv("G9_CARDS_SHARE") ? atof(getenv("G9_CARDS_SHARE")) : 3000;
        int best = 0;
        double bv = 1e30;
        for (int i = 0; i < (int) C_.size(); ++i) {
            size_t have = 0;
            for (auto & P : C_[i].hist) if (extends(T, P)) have = std::max(have, std::min(P.size(), T.size()));
            double v = (double) (T.size() - have) + share * C_[i].run + (C_[i].run >= per_ ? 1e7 * (C_[i].run - per_ + 1) : 0) + (double) C_[i].hist.size() / 64;
            if (v < bv) { bv = v; best = i; }
        }
        return best;
    }
    const Replicas rep_;
    int per_ = 1, n_ctx_ = 0;
    mutable std::mutex mu_;        // run, hist
    std::vector<Card> C_;
};

// Inkling 2 Mini: one sequence, requests in turn (the HTTP thread runs its request under the lock)
class InkEngine : public GenEngine {
public:
    InkEngine(const std::string & path, int n_ctx, bool kv_q8, int dev = 0) : n_ctx_(n_ctx), dev_(dev) {
        tx = std::make_unique<Text>(path);
        G9_CK(hipSetDevice(dev));   // the llama backend init leaves another card current; requests run on HTTP threads (card 0 unless set)
        f_.open(path);
        mc_ = load_config(f_);
        InkOptions o; o.n_ctx = n_ctx; o.kv_q8 = kv_q8;
        if (getenv("G9_INK_UB")) o.n_ubatch = atoi(getenv("G9_INK_UB"));
        // G9_INK_SPEC: drafts copied from the context, a step at most (0: off); FlintSpec picks how many a step
        is_.dmax = std::max(0, std::min({7, FlintSpec::envi("G9_INK_SPEC", INK_SPEC_DEFAULT), o.n_ubatch - 1}));
        is_.mn = std::max(2, FlintSpec::envi("G9_INK_SPEC_MIN", 4));
        is_.fixed = FlintSpec::envi("G9_INK_SPEC_FIXED", 0) != 0;
        static const double ms0[8] = {10.6, 15.0, 17.5, 20.0, 22.5, 25.0, 27.5, 30.0};
        std::copy(ms0, ms0 + 8, is_.ms);
        if (is_.dmax > 0) o.n_verify = is_.dmax + 1;
        m_ = std::make_unique<Inkling>(f_, mc_.ink, o);
        if (is_.dmax > 0 && !m_->chain_ok()) is_.dmax = 0;   // verify_seq needs the device embedding
        if (is_.dmax > 0) fprintf(stderr, "g9-server: Inkling: drafts copied from the context, up to %d a step (G9_INK_SPEC=0: off)\n", is_.dmax);
        // VRAM checkpoints: ckpt_vram_per_slot(1), 4 unless G9_CKPT_VRAM, the count the fit check reserved (2.1.2 and PR #5
        // kept 4 here whatever G9_CKPT_VRAM said, so G9_CKPT_VRAM=0 fitted a context that the 4 then did not leave room for)
        ck_ = std::make_unique<CheckpointStore>(m_->state_regions(), ckpt_vram_per_slot(1), ckpt_host_bytes());
        warmup();
    }
    // G9_WARMUP (default 1; --no-warmup): at load, a dummy prompt of one ubatch + 160 tokens through forward, its last
    // token's logits and one decode step, then reset (no state kept: the first request starts as before). The first
    // request paid the one-time costs (measured, Inkling-2-Mini UD-Q4_K_XL, 5848-token prompt: 7.09 s cold vs 6.16 s).
    void warmup() {
        if (getenv("G9_WARMUP") && atoi(getenv("G9_WARMUP")) == 0) return;
        const auto t0 = clk::now();
        Inkling & m = *m_;
        const int n = std::min(m.n_ubatch() + 160, n_ctx_ - 64);
        if (n < 2) return;
        std::vector<int32_t> w(n);
        for (int i = 0; i < n; ++i) w[i] = 1000 + (int32_t) ((int64_t) i * 7 % 997);
        m.reset();
        for (int a = 0; a < n - 1;) { const int k = std::min(m.n_ubatch(), n - 1 - a); m.forward(&w[a], k, false); a += k; }
        m.forward(&w[n - 1], 1, false);
        std::vector<float> lg(m.n_vocab());
        m.logits_to_host(lg.data());
        m.decode(w[0]);
        m.logits_to_host(lg.data());
        if (is_.dmax > 0) { m.verify_seq(&w[1], is_.dmax + 1); m.verify_keep(1); }   // a verify's kernels
        G9_CK(hipStreamSynchronize(m.stream()));
        m.reset();
        fprintf(stderr, "g9-server: warm-up %.2f s (--no-warmup skips)\n", std::chrono::duration<double>(clk::now() - t0).count());
    }
    int n_slots() const override { return 1; }
    int n_embd() const override { return mc_.ink.n_embd; }
    GenOut generate(const std::vector<int32_t> & T, const GenReq & r, const std::function<bool(const std::string &, bool)> & on_text) override {
        if (T.empty()) throw std::runtime_error("empty prompt");
        if ((int) T.size() + 8 > n_ctx_) throw std::runtime_error("prompt longer than the context (" + std::to_string(n_ctx_) + ")");
        for (auto & im : r.imgs) {   // image rows: sequential spans only (Vision::sequential), inside the prompt, not its last token
            if (!im.seq || im.ny != 1 || !im.embd) throw std::runtime_error("internal: Inkling takes sequential image rows only");
            if (im.at < 0 || im.at + im.nx >= (int) T.size()) throw std::runtime_error("internal: an image span outside the prompt");
            if ((int) im.embd->size() != im.nx * mc_.ink.n_embd) throw std::runtime_error("internal: image rows are not the decoder width");
            if (im.id.empty()) throw std::runtime_error("internal: an image span without its identity");
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (dev_) G9_CK(hipSetDevice(dev_));   // an HTTP thread: its current card is 0 (lazy buffers are made on it)
        Inkling & m = *m_;
        GenOut out;
        const int N = (int) T.size();
        out.n_prompt = N;
        auto t0 = clk::now();
        // a prefix length that cuts an image span: back to the span's start (a span is reused whole or recomputed)
        auto uncut = [&](size_t n) {
            for (auto & im : r.imgs) if ((size_t) im.at < n && n < (size_t) (im.at + im.nx)) return (size_t) im.at;
            return n;
        };
        // this request's image spans, by full identity (position, rows, image SHA-256)
        std::vector<ImgKey> req;
        for (auto & im : r.imgs) req.push_back({im.at, im.nx, im.id});
        // prefix reuse; else the longest checkpoint within the prefix T shares with the state (a checkpoint holds no
        // full-attention rows: those past the shared prefix may belong to another prompt now). Images: the shared
        // prefix ends at the first image span (of the state's or the request's) whose identity differs, whatever its
        // placeholder ids; a checkpoint is taken only if the image spans it holds are the request's.
        size_t L = 0;
        while (L < cur_.size() && L < T.size() && cur_[L] == T[L]) ++L;
        L = std::min(L, img_agree(cur_imgs_, req, L));
        if (!r.imgs.empty()) L = uncut(L);
        if (L < cur_.size() || L >= (size_t) N || m.n_past() != (int) cur_.size()) {
            const std::vector<int32_t> pre(T.begin(), T.begin() + std::min<size_t>(L, N - 1));
            size_t rr = ck_->restore_longest(pre, m.stream(), [&](const std::vector<int32_t> & p, const std::string & id) { return id == img_ident(req, p.size()); });
            if (rr > 0 && uncut(rr) != rr) rr = 0;   // never inside an image: cold (the safe fallback)
            if (rr == 0) m.reset();
            m.set_n_past((int) rr);
            cur_.assign(T.begin(), T.begin() + rr);
            L = rr;
        }
        if (ckpt_drop_past()) ck_->drop_after(L);
        cur_imgs_.clear();   // the state's spans: below L now, the request's as the prefill goes (whole spans)
        for (auto & k : req) if ((size_t) k.at < L) cur_imgs_.push_back(k);
        out.n_reused = (int) L;
        out.enc_hits = r.enc_hits;
        for (auto & im : r.imgs) {
            out.img_rows += im.nx;
            out.img_rows_reused += std::max(0, std::min((int) L, im.at + im.nx) - im.at);
        }
        std::vector<const float *> rows;   // forward_rows: a chunk's image rows (null: a text token)
        try {
            auto feed = [&](int a, int e) {
                while (a < e) {
                    const int n = std::min(m.n_ubatch(), e - a);
                    bool img = false;
                    if (!r.imgs.empty()) {
                        rows.assign(n, nullptr);
                        for (auto & im : r.imgs)
                            for (int t = std::max(a, im.at); t < std::min(a + n, im.at + im.nx); ++t) {
                                rows[t - a] = im.embd->data() + (size_t) (t - im.at) * mc_.ink.n_embd;
                                img = true;
                            }
                    }
                    if (img) m.forward_rows(&T[a], rows.data(), n);
                    else m.forward(&T[a], n, false);
                    cur_.insert(cur_.end(), T.begin() + a, T.begin() + a + n);
                    a += n;
                    if (a < N && ink_gone() && r.gone && r.gone->load(std::memory_order_relaxed)) throw ReadGone();
                }
            };
            // images: a checkpoint where the last image span ends, so a later question about the same images (an
            // edited tail) restores there instead of encoding nothing but prefilling every row again. Cold and warm
            // requests split the prefill at the same place.
            int z = 0;
            for (auto & im : r.imgs) z = std::max(z, im.at + im.nx);
            auto feed_images = [&](int a, int e) {
                if (a < z && z <= e && z < N - 1) {
                    feed(a, z);
                    ck_save(std::vector<int32_t>(T.begin(), T.begin() + z), req);
                    a = z;
                }
                feed(a, e);
            };
            if (edit_checkpoint) {
                ck_->prefill(T, (int) L, m.stream(), feed_images, [] {}, [&](size_t n) { return img_ident(req, n); });
            } else if ((int) L < N - 1) {
                feed_images((int) L, N - 1);
                ck_save(std::vector<int32_t>(T.begin(), T.end() - 1), req);
            }
            feed(std::max((int) L, N - 1), N);
            cur_imgs_ = req;
            Sampler smp(r.sp, m.n_vocab());
            if (r.grammar) smp.set_tool_grammar(*tx, *r.grammar);   // response_format (a lazy grammar from <|content_text|>)
            std::vector<float> lg(m.n_vocab());
            // sampling with top_k <= 64 (no grammar, logprobs or forced tool block): the device top-K, K values to the
            // host (the same token as the sampler over all logits). G9_INK_TOPK=0: the full row (A/B)
            static const bool topk_env = !getenv("G9_INK_TOPK") || atoi(getenv("G9_INK_TOPK")) != 0;
            const int tkK = topk_env && !r.grammar && r.logprobs < 0 && r.ink_call < 0 ? smp.topk_needed() : 0;
            int32_t tki[64]; float tkv[64];
            auto fetch = [&] { if (tkK > 0) m.topk_to_host(tkK, tki, tkv); else m.logits_to_host(lg.data()); };
            fetch();
            auto t1 = clk::now();
            out.t_prompt = std::chrono::duration<double>(t1 - t0).count();
            const int max_new = std::min(r.max_tokens, n_ctx_ - N - 8);
            size_t maxstop = 0;
            for (auto & x : r.stop) maxstop = std::max(maxstop, x.size());
            out.finish = "length";
            bool thought = false;
            // greedy chain (plain greedy: no penalties, grammar, logprobs or forced tool block): the token is the device
            // argmax, and decode i + 2 is queued before the host reads token i (its text, stops and streaming overlap
            // the GPU). A decode can run one token past the end: the state then holds that token too (cur_ says so).
            static const bool chain_env = !getenv("G9_INK_CHAIN") || atoi(getenv("G9_INK_CHAIN")) != 0;
            // drafts copied from the context (is_.dmax > 0, the device top-K is enough): the pending token and the drafts
            // in one verify_seq; each row's pick is taken as one token a step would, while it is the next draft.
            const bool spec = is_.dmax > 0 && tkK > 0;
            if (spec) {
                auto emit = [&](int32_t y) {   // false: the reply ends
                    smp.accept(y);
                    is_.tok(y);
                    if (tx->is_eog(y)) { out.finish = "stop"; return false; }
                    const size_t before_piece = out.text.size();
                    out.text += tx->piece(y, true);
                    ++out.n_gen;
                    static const std::string TXB = "<|content_text|>";
                    const size_t tb = out.text.rfind("<|content_");
                    const bool in_text = tb != std::string::npos && out.text.compare(tb, TXB.size(), TXB) == 0;
                    if (trim_new_stop(out.text, before_piece, r.stop, out.stop_word, in_text ? tb + TXB.size() : std::string::npos)) {
                        out.finish = "stop"; return false;
                    }
                    if (out.n_gen >= max_new) return false;
                    const size_t safe = utf8_ok(out.text.substr(0, out.text.size() - std::min(out.text.size(), maxstop ? maxstop - 1 : 0)));
                    if (!on_text(out.text.substr(0, safe), false)) { out.finish = "cancelled"; return false; }
                    return true;
                };
                std::vector<int32_t> ri(8 * 64); std::vector<float> rv(8 * 64);
                long drafts = 0, kept = 0;
                int32_t y = max_new > 0 ? smp.sample_topk(tki, tkv, tkK) : 0;
                is_.begin();
                for (bool more = max_new > 0; more;) {
                    if (!emit(y)) break;
                    int32_t dr[8], rows[8];
                    cur_.push_back(y);
                    const int nd = is_.choose(dr, std::min({is_.find(cur_.data(), (int) cur_.size(), dr), max_new - out.n_gen, is_.dmax}));
                    cur_.pop_back();
                    const auto ta = clk::now();
                    if (nd <= 0) {
                        m.decode(y);
                        cur_.push_back(y);
                        fetch();
                        y = smp.sample_topk(tki, tkv, tkK);
                        is_.time(0, std::chrono::duration<double, std::milli>(clk::now() - ta).count());
                        continue;
                    }
                    rows[0] = y;
                    std::copy(dr, dr + nd, rows + 1);
                    m.verify_seq(rows, nd + 1);
                    m.topk_rows(nd + 1, tkK, ri.data(), rv.data());
                    int j = 0;
                    for (;;) {
                        const int32_t u = smp.sample_topk(&ri[(size_t) j * tkK], &rv[(size_t) j * tkK], tkK);
                        if (j < nd && u == dr[j]) {
                            ++j;
                            if (!emit(u)) { more = false; break; }
                            continue;
                        }
                        y = u;
                        break;
                    }
                    m.verify_keep(j + 1);
                    cur_.insert(cur_.end(), rows, rows + j + 1);
                    drafts += nd; kept += j;
                    is_.seen(nd, j);
                    if (more) is_.time(nd, std::chrono::duration<double, std::milli>(clk::now() - ta).count());
                }
                if (drafts > 0) fprintf(stderr, "g9-server: Inkling drafts %ld, kept %ld (%.0f %%)\n", drafts, kept, 100.0 * kept / drafts);
            }
            const bool chain = !spec && chain_env && m.chain_ok() && smp.topk_needed() == 1 && !r.grammar && r.logprobs < 0 && r.ink_call < 0;
            int read = 0, launched = 0;
            std::vector<int32_t> got;   // the tokens read so far (chain)
            if (chain) { m.argmax_async(0); if (launched < max_new) { m.decode_next(); m.argmax_async(1); ++launched; } }
            while (!spec && out.n_gen < max_new) {
                int32_t y;
                if (chain) {
                    y = m.argmax_wait(read & 1);
                    if (launched < max_new) { m.decode_next(); m.argmax_async(read & 1); ++launched; }
                    ++read; got.push_back(y);
                } else
                    y = tkK > 0 ? smp.sample_topk(tki, tkv, tkK) : smp.sample(lg.data());
                if (r.ink_call >= 0 && (y == r.ink_text || (y == r.ink_think && thought))) y = r.ink_call;
                if (y == r.ink_think) thought = true;
                if (!smp.allowed(y)) {   // the grammar refuses it: the sampler's pick among the allowed tokens
                    y = smp.sample_allowed(lg.data(), y);
                }
                smp.accept(y);
                if (tx->is_eog(y)) { out.finish = "stop"; break; }
                if (r.logprobs >= 0) out.lps.push_back(token_logprob(lg.data(), (int) lg.size(), y, r.logprobs));
                const size_t before_piece = out.text.size();
                out.text += tx->piece(y, true);   // Inkling's reply blocks are control tokens (Text::inkling_parse)
                ++out.n_gen;
                bool stopped = false;
                // a request's stop string ends the reply in a text block only (not in thinking or a tool call);
                // the template's own stops (control tokens, "<|...") anywhere
                static const std::string TXB = "<|content_text|>";
                const size_t tb = out.text.rfind("<|content_");
                const bool in_text = tb != std::string::npos && out.text.compare(tb, TXB.size(), TXB) == 0;
                stopped = trim_new_stop(out.text, before_piece, r.stop, out.stop_word, in_text ? tb + TXB.size() : std::string::npos);
                if (stopped) { out.finish = "stop"; break; }
                if (out.n_gen >= max_new) break;
                const size_t safe = utf8_ok(out.text.substr(0, out.text.size() - std::min(out.text.size(), maxstop ? maxstop - 1 : 0)));
                if (!on_text(out.text.substr(0, safe), false)) { out.finish = "cancelled"; break; }
                if (chain) continue;   // decoded already (cur_ below)
                m.decode(y);
                cur_.push_back(y);
                fetch();
            }
            if (chain) {   // the tokens the queued decodes fed: 0 .. launched - 1 (one may not be read yet)
                G9_CK(hipStreamSynchronize(m.stream()));
                for (int i = 0; i < launched; ++i) cur_.push_back(i < read ? got[i] : m.argmax_wait(i & 1));
            }
            out.t_gen = std::chrono::duration<double>(clk::now() - t1).count();
        } catch (const ReadGone &) {   // G9_INK_GONE: the client left while its prompt was read
            if (r.imgs.empty() && m.n_past() == (int) cur_.size() && cur_.size() > L) {
                ck_save(cur_, req);   // a retry, or another request in between, goes on from here
                G9_CK(hipStreamSynchronize(m.stream()));
                fprintf(stderr, "g9-server: the client left while its prompt was read: the %zu tokens read so far are kept\n", cur_.size());
            } else { m.reset(); cur_.clear(); cur_imgs_.clear(); }
            out.finish = "cancelled";
            out.t_prompt = std::chrono::duration<double>(clk::now() - t0).count();
        } catch (...) {
            m.reset(); cur_.clear(); cur_imgs_.clear();   // the state is unknown after an error: the next request restores or starts over
            throw;
        }
        fprintf(stderr, "g9-server: prompt %d (%d reused) %.2f s, %d generated (%s), %.1f tok/s\n", out.n_prompt, out.n_reused, out.t_prompt,
                out.n_gen, out.finish.c_str(), out.t_gen > 0 ? out.n_gen / out.t_gen : 0.0);
        if (!r.imgs.empty())
            fprintf(stderr, "g9-server: images %zu, rows %d: encoder cache hits %d, decoder prefix reused %d of %d image rows (%d of %d tokens)\n",
                    r.imgs.size(), out.img_rows, out.enc_hits, out.img_rows_reused, out.img_rows, out.n_reused, out.n_prompt);
        on_text(out.text, true);
        return out;
    }
private:
    GGUFFile f_;
    ModelConfig mc_;
    std::unique_ptr<Inkling> m_;
    FlintSpec is_;
    static constexpr int INK_SPEC_DEFAULT = 7;
    std::unique_ptr<CheckpointStore> ck_;
    std::vector<int32_t> cur_;   // the tokens the state holds
    // the image spans the state holds, by full identity (src/core/img_ident.h)
    std::vector<ImgKey> cur_imgs_;
    void ck_save(const std::vector<int32_t> & p, const std::vector<ImgKey> & req) { ck_->save(p, m_->stream(), img_ident(req, p.size())); }
    int n_ctx_;
    int dev_ = 0;   // the card (G9_INK_CARDS, ink_card)
    std::mutex mu_;
};

// Gemma 4 26B-A4B (arch "gemma4"): one sequence, text and still images (--mmproj sequential rows), optional MTP head + adaptive
// Gemma4Drafts + turn-start checkpoints.
class Gemma4Engine : public GenEngine {
public:
    Gemma4Engine(const std::string & path, int n_ctx, int dev, const std::string & draft, int depth, float gap)
        : n_ctx_(n_ctx), dev_(dev), depth_(draft.empty() ? 0 : depth), gap_(gap) {
        tx = std::make_unique<Text>(path);
        G9_CK(hipSetDevice(dev));
        f_.open(path);
        mc_ = load_config(f_);
        if (!draft.empty()) head_.open(draft);
        m_ = std::make_unique<Gemma4>(f_, mc_.gemma, n_ctx, draft.empty() ? nullptr : &head_);
        ck_ = std::make_unique<CheckpointStore>(m_->state_regions(), 0, ckpt_host_bytes());
        if (const auto id = tx->tokenize("<|turn>", false, true); id.size() == 1) turn_ = id[0];
        warmup();
    }
    void warmup() {
        if (getenv("G9_WARMUP") && atoi(getenv("G9_WARMUP")) == 0) return;
        const auto t0 = clk::now();
        Gemma4 & m = *m_;
        const int n = std::min(Gemma4::chunk + 16, n_ctx_ - 32);
        if (n < 4) return;
        std::vector<int32_t> w(n);
        for (int i = 0; i < n; ++i) w[i] = 1000 + (int32_t) ((int64_t) i * 7 % 997);
        m.reset();
        for (int a = 0; a < n;) { const int k = std::min(Gemma4::chunk, n - a); m.read(&w[a], k, a + k == n); a += k; }
        std::vector<float> lg(m.n_vocab());
        m.logits_to_host(lg.data());
        int32_t col[Gemma4::few];
        for (int i = 0; i < Gemma4::few; ++i) col[i] = w[i];
        m.check(col, std::min(Gemma4::few, 4));
        m.keep(1);
        G9_CK(hipStreamSynchronize(m.stream()));
        m.reset();
        fprintf(stderr, "g9-server: warm-up %.2f s (--no-warmup skips)\n", std::chrono::duration<double>(clk::now() - t0).count());
    }
    int n_slots() const override { return 1; }
    int n_embd() const override { return m_->n_embd(); }
    GenOut generate(const std::vector<int32_t> & T, const GenReq & r, const std::function<bool(const std::string &, bool)> & on_text) override {
        Gemma4 & m = *m_;
        if (T.empty()) throw std::runtime_error("empty prompt");
        if ((int) T.size() + 8 > n_ctx_) throw std::runtime_error("prompt longer than the context (" + std::to_string(n_ctx_) + ")");
        for (auto & im : r.imgs) {
            if (!im.seq || im.ny != 1 || !im.embd) throw std::runtime_error("internal: Gemma 4 takes sequential image rows only");
            if (im.at < 0 || im.at + im.nx >= (int) T.size()) throw std::runtime_error("internal: an image span outside the prompt");
            if ((int) im.embd->size() != im.nx * m.n_embd()) throw std::runtime_error("internal: image rows are not the decoder width");
            if (im.nx > Gemma4::chunk) throw std::runtime_error("an image of more than " + std::to_string(Gemma4::chunk) + " rows");
            if (im.id.empty()) throw std::runtime_error("internal: an image span without its identity");
        }
        std::lock_guard<std::mutex> lk(mu_);
        G9_CK(hipSetDevice(dev_));
        GenOut out;
        const int N = (int) T.size();
        out.n_prompt = N;
        const auto t0 = clk::now();
        auto uncut = [&](size_t n) {
            for (auto & im : r.imgs) if ((size_t) im.at < n && n < (size_t) (im.at + im.nx)) return (size_t) im.at;
            return n;
        };
        std::vector<ImgKey> req;
        for (auto & im : r.imgs) req.push_back({im.at, im.nx, im.id});
        size_t L = 0;
        while (L < cur_.size() && L < T.size() && cur_[L] == T[L]) ++L;
        L = std::min(L, img_agree(cur_imgs_, req, L));
        L = std::min<size_t>(L, N - 1);
        L = uncut(L);
        if (L < cur_.size() || m.n_past() != (int) cur_.size()) {
            const std::vector<int32_t> pre(T.begin(), T.begin() + L);
            size_t rr = ck_->restore_longest(pre, m.stream(), [&](const std::vector<int32_t> & p, const std::string & id) { return id == img_ident(req, p.size()); });
            if (rr > 0 && uncut(rr) != rr) rr = 0;
            if (rr == 0) m.reset();
            else m.resume((int) rr);
            cur_.assign(T.begin(), T.begin() + rr);
            L = rr;
        }
        if (ckpt_drop_past()) ck_->drop_after(L);
        cur_imgs_.clear();
        for (auto & k : req) if ((size_t) k.at < L) cur_imgs_.push_back(k);
        out.n_reused = (int) L;
        out.enc_hits = r.enc_hits;
        for (auto & im : r.imgs) {
            out.img_rows += im.nx;
            out.img_rows_reused += std::max(0, std::min((int) L, im.at + im.nx) - im.at);
        }
        std::vector<float> lg(m.n_vocab());
        try {
            auto feed = [&](int a, int e) {
                while (a < e) {
                    const ImgSpan * im = nullptr;
                    int n = std::min(Gemma4::chunk, e - a);
                    for (auto & s : r.imgs) {
                        if (s.at == a) im = &s;
                        else if (s.at > a && s.at < a + n) n = s.at - a;
                    }
                    if (im) {
                        n = im->nx;
                        if (a + n > e) throw std::runtime_error("internal: a pass cut inside an image");
                        m.read_rows(im->embd->data(), n, false);
                    } else {
                        m.read(&T[a], n, a + n == N);
                        if (a + n == N) m.logits_to_host(lg.data());
                    }
                    cur_.insert(cur_.end(), T.begin() + a, T.begin() + a + n);
                    a += n;
                    if (a < N && r.gone && r.gone->load(std::memory_order_relaxed)) throw ReadGone();
                }
            };
            // Save a checkpoint at the start of the last turn (if present) or via CheckpointStore::prefill
            int cut = 0;
            if (turn_ >= 0) {
                for (int i = N - 2; i > (int) L; --i) if (T[i] == turn_) { cut = i; break; }
                if (cut > 0 && (int) uncut((size_t) cut) != cut) cut = 0;
            }
            if (cut > (int) L) {
                if (r.sys_end > (int) L && r.sys_end < cut && (int) uncut((size_t) r.sys_end) == r.sys_end) {
                    feed((int) L, r.sys_end);
                    ck_->save(std::vector<int32_t>(T.begin(), T.begin() + r.sys_end), m.stream(), img_ident(req, r.sys_end));
                    L = (size_t) r.sys_end;
                }
                feed((int) L, cut);
                ck_->save(std::vector<int32_t>(T.begin(), T.begin() + cut), m.stream(), img_ident(req, cut));
                feed(cut, N - 1);
            } else {
                ck_->prefill(T, (int) L, m.stream(), feed, [] {}, [&](size_t n) { return img_ident(req, n); }, r.sys_end, true);
            }
            cur_imgs_ = req;
            feed(std::max((int) cur_.size(), N - 1), N);
            Sampler smp(r.sp, m.n_vocab());
            if (r.grammar) smp.set_tool_grammar(*tx, *r.grammar);
            const auto t1 = clk::now();
            out.t_prompt = std::chrono::duration<double>(t1 - t0).count();
            const int max_new = std::min(r.max_tokens, n_ctx_ - N - 8);
            size_t maxstop = 0;
            for (auto & x : r.stop) maxstop = std::max(maxstop, x.size());
            out.finish = "length";
            auto pick = [&]() {
                int32_t y = smp.sample(lg.data());
                if (!smp.allowed(y)) y = smp.sample_allowed(lg.data(), y);
                return y;
            };
            auto emit = [&](int32_t y) {
                smp.accept(y);
                if (tx->is_eog(y)) { out.finish = "stop"; return false; }
                if (r.logprobs >= 0) out.lps.push_back(token_logprob(lg.data(), (int) lg.size(), y, r.logprobs));
                const size_t before_piece = out.text.size();
                out.text += tx->piece(y, std::binary_search(r.keep.begin(), r.keep.end(), y));
                ++out.n_gen;
                if (trim_new_stop(out.text, before_piece, r.stop, out.stop_word)) { out.finish = "stop"; return false; }
                if (out.n_gen >= max_new) return false;
                const size_t safe = utf8_ok(out.text.substr(0, out.text.size() - std::min(out.text.size(), maxstop ? maxstop - 1 : 0)));
                if (!on_text(out.text.substr(0, safe), false)) { out.finish = "cancelled"; return false; }
                return true;
            };
            int32_t y = max_new > 0 ? pick() : 0;
            g9_grammar_stats gstats;
            const bool allow_spec = r.logprobs < 0 &&
                                    g9_grammar_allow_spec(r.grammar != nullptr, r.grammar ? r.grammar->grammar_lazy : true);
            for (bool more = max_new > 0; more;) {
                if (!emit(y)) break;
                const int room = std::min(max_new - out.n_gen, n_ctx_ - (int) cur_.size() - 8);
                const int max_d = allow_spec && room > 1 ? std::min(room - 1, Gemma4::few - 1) : 0;
                int32_t col[Gemma4::few];
                col[0] = y;
                int nd = 0;
                bool from_grammar = false;
                if (max_d >= 2 && g9_grammar_spec_enabled() && smp.constrained()) {
                    const g9_grammar_stats gs0 = gstats;
                    nd = g9_grammar_try_jump(smp, col + 1, max_d, 2, &gstats);
                    g9_met_record_grammar(gs0, gstats);
                    if (nd >= 2) from_grammar = true;
                }
                if (nd == 0 && max_d >= 1) {
                    nd = drafts_.propose(m, cur_, y, max_d, depth_, gap_, col + 1);
                    if (g9_grammar_spec_enabled() && smp.constrained()) {
                        const g9_grammar_stats gs0 = gstats;
                        nd = g9_grammar_augment_drafts(smp, col + 1, nd, max_d, &gstats, &from_grammar);
                        g9_met_record_grammar(gs0, gstats);
                    }
                }
                const int n = 1 + nd;
                m.check(col, n);
                const int K = r.grammar || r.logprobs >= 0 ? 0 : smp.topk_needed();
                int32_t ids[Gemma4::few * 64];
                float vals[Gemma4::few * 64];
                if (K) m.topk(n, K, ids, vals);
                auto pick_at = [&](int row) {
                    if (K) return smp.sample_topk(ids + row * K, vals + row * K, K);
                    m.logits_to_host(lg.data(), row);
                    return pick();
                };
                int i = 0;
                for (y = pick_at(0); i + 1 < n && y == col[i + 1]; y = pick_at(i)) {
                    ++i;
                    if (!(more = emit(y))) break;
                }
                m.keep(i + 1);
                if (!from_grammar) drafts_.result(nd, i);
                cur_.insert(cur_.end(), col, col + i + 1);
                ++out.cycles;
                out.accepted += i;
                auto & by = out.by[from_grammar ? 0 : (drafts_.from_text ? 1 : 0)];
                ++by.cycles; by.tokens += nd; by.kept += i;
            }
            gstats.log("g9-server: Gemma 4");
            out.t_gen = std::chrono::duration<double>(clk::now() - t1).count();
        } catch (const ReadGone &) {
            m.reset(); cur_.clear(); cur_imgs_.clear();
            out.finish = "cancelled";
            out.t_prompt = std::chrono::duration<double>(clk::now() - t0).count();
        } catch (...) {
            m.reset(); cur_.clear(); cur_imgs_.clear();
            throw;
        }
        fprintf(stderr, "g9-server: Gemma 4 prompt %d (%d reused) %.2f s, %d generated (%s), %.1f tok/s\n", out.n_prompt, out.n_reused,
                out.t_prompt, out.n_gen, out.finish.c_str(), out.t_gen > 0 ? out.n_gen / out.t_gen : 0.0);
        on_text(out.text, true);
        return out;
    }
private:
    GGUFFile f_, head_;
    ModelConfig mc_;
    std::unique_ptr<Gemma4> m_;
    std::unique_ptr<CheckpointStore> ck_;
    std::vector<int32_t> cur_;
    std::vector<ImgKey> cur_imgs_;
    Gemma4Drafts drafts_;
    int n_ctx_, dev_ = 0, depth_ = 0;
    float gap_ = 0;
    int32_t turn_ = -1;
    std::mutex mu_;
};

// Flint (arch "flint"): one sequence, InkEngine's way without images or the greedy chain. Prefix reuse, else the longest
// checkpoint (the sliding-window rings, Flint::state_regions) within the prefix the request shares with the state; the
// full-attention rows below it are the state's own. Tokens and stop strings as Engine::emit (the template's preserved
// control tokens printed into the reply).
class FlintEngine : public GenEngine {
public:
    FlintEngine(const std::string & path, int n_ctx, int dev = 0) : n_ctx_(n_ctx), dev_(dev) {
        tx = std::make_unique<Text>(path);
        G9_CK(hipSetDevice(dev));
        f_.open(path);
        mc_ = load_config(f_);
        FlintOptions o; o.n_ctx = n_ctx; o.swa_keep = flint_swa_keep();
        if (getenv("G9_FLINT_UB")) o.n_ubatch = atoi(getenv("G9_FLINT_UB"));
        fs_.init(FLINT_SPEC_DEFAULT);   // G9_FLINT_SPEC: drafts copied from the context a cycle at most (0: off), flint_spec.h
        fs_.dmax = std::max(0, std::min(fs_.dmax, o.n_ubatch - 1));
        if (fs_.dmax > 0) o.spec_rows = fs_.dmax + 1;
        m_ = std::make_unique<Flint>(f_, mc_.flint, o);
        if (fs_.dmax > 0) fprintf(stderr, "g9-server: Flint: drafts copied from the context, up to %d a step (G9_FLINT_SPEC=0: off)\n", fs_.dmax);
        ck_ = std::make_unique<CheckpointStore>(m_->state_regions(), flint_ckpt_vram(), ckpt_host_bytes());
        warmup();
    }
    // VRAM checkpoints (G9_FLINT_CKPT_VRAM, default 0: host RAM only; a ring set is ~400 MB with the default keep)
    static int flint_ckpt_vram() { return getenv("G9_FLINT_CKPT_VRAM") ? std::max(0, atoi(getenv("G9_FLINT_CKPT_VRAM"))) : 0; }
    // G9_FLINT_SWA_KEEP (default 4096): extra sliding-window ring rows (~0.29 GB), so a new request that shares all but
    // the last n_ubatch + keep tokens of the state (a reply's reasoning left out of the history, an edited last
    // message) goes back without a checkpoint
    static int flint_swa_keep() { return getenv("G9_FLINT_SWA_KEEP") ? std::max(0, atoi(getenv("G9_FLINT_SWA_KEEP"))) : 4096; }
    // G9_WARMUP (default 1): one ubatch + 160 tokens and a decode step at load (the kernels' code objects load lazily:
    // the first prefill paid ~0.9 s), then reset
    void warmup() {
        if (getenv("G9_WARMUP") && atoi(getenv("G9_WARMUP")) == 0) return;
        const auto t0 = clk::now();
        Flint & m = *m_;
        const int n = std::min(m.n_ubatch() + 160, n_ctx_ - 64);
        if (n < 2) return;
        std::vector<int32_t> w(n);
        for (int i = 0; i < n; ++i) w[i] = 1000 + (int32_t) ((int64_t) i * 7 % 997);
        m.reset();
        for (int a = 0; a < n - 1;) { const int k = std::min(m.n_ubatch(), n - 1 - a); m.forward(&w[a], k, false); a += k; }
        m.forward(&w[n - 1], 1, false);
        std::vector<float> lg(m.n_vocab());
        m.logits_to_host(lg.data());
        m.decode(w[0]);
        m.logits_to_host(lg.data());
        if (fs_.dmax > 0 && n >= fs_.dmax + 2) { m.forward(&w[1], fs_.dmax + 1, true); m.logits_to_host(lg.data(), fs_.dmax); }   // a verify's kernels
        G9_CK(hipStreamSynchronize(m.stream()));
        m.reset();
        fprintf(stderr, "g9-server: warm-up %.2f s (--no-warmup skips)\n", std::chrono::duration<double>(clk::now() - t0).count());
    }
    int n_slots() const override { return 1; }
    int n_embd() const override { return mc_.flint.n_embd; }
    GenOut generate(const std::vector<int32_t> & T, const GenReq & r, const std::function<bool(const std::string &, bool)> & on_text) override {
        if (T.empty()) throw std::runtime_error("empty prompt");
        if ((int) T.size() + 8 > n_ctx_) throw std::runtime_error("prompt longer than the context (" + std::to_string(n_ctx_) + ")");
        if (!r.imgs.empty()) throw std::runtime_error("Flint takes text only");
        std::lock_guard<std::mutex> lk(mu_);
        if (dev_) G9_CK(hipSetDevice(dev_));
        Flint & m = *m_;
        GenOut out;
        const int N = (int) T.size();
        out.n_prompt = N;
        auto t0 = clk::now();
        size_t L = 0;
        while (L < cur_.size() && L < T.size() && cur_[L] == T[L]) ++L;
        L = std::min<size_t>(L, N - 1);   // at least the last prompt token is read (its logits)
        if (L > 0 && L < cur_.size() && m.n_past() == (int) cur_.size() && (int) L >= m.rewind_min()) {
            m.set_n_past((int) L);   // the rings still hold the window before L: back without a checkpoint
            cur_.resize(L);
        }
        if (L < cur_.size() || m.n_past() != (int) cur_.size()) {
            const std::vector<int32_t> pre(T.begin(), T.begin() + L);
            size_t rr = ck_->restore_longest(pre, m.stream(), [](const std::vector<int32_t> &, const std::string &) { return true; });
            if (rr == 0) m.reset();
            m.set_restored((int) rr);
            cur_.assign(T.begin(), T.begin() + rr);
            L = rr;
        }
        if (ckpt_drop_past()) ck_->drop_after(L);
        out.n_reused = (int) L;
        try {
            auto feed = [&](int a, int e) {
                while (a < e) {
                    const int n = std::min(m.n_ubatch(), e - a);
                    m.forward(&T[a], n, false);
                    cur_.insert(cur_.end(), T.begin() + a, T.begin() + a + n);
                    a += n;
                    if (a < N && ink_gone() && r.gone && r.gone->load(std::memory_order_relaxed)) throw ReadGone();
                }
            };
            if (edit_checkpoint) {
                ck_->prefill(T, (int) L, m.stream(), feed, [] {}, [](size_t) { return std::string(); });
            } else if ((int) L < N - 1) {
                feed((int) L, N - 1);
                ck_->save(std::vector<int32_t>(T.begin(), T.end() - 1), m.stream(), "");
            }
            feed(std::max((int) L, N - 1), N);
            Sampler smp(r.sp, m.n_vocab());
            if (r.grammar) smp.set_tool_grammar(*tx, *r.grammar);
            std::vector<float> lg(m.n_vocab());
            m.logits_to_host(lg.data());
            auto t1 = clk::now();
            out.t_prompt = std::chrono::duration<double>(t1 - t0).count();
            const int max_new = std::min(r.max_tokens, n_ctx_ - N - 8);
            size_t maxstop = 0;
            for (auto & x : r.stop) maxstop = std::max(maxstop, x.size());
            out.finish = "length";
            // G9_THINK_ROOM (default on): the thinking closes at three quarters of max_tokens (at least 512 tokens left for
            // the answer; a cap under 1024 is left as it is) or at the client's thinking budget, with a closing sentence and
            // </think> read at once, so a reply that keeps thinking (a loop) still ends with an answer
            int think_budget = 0, n_think = 0;
            bool in_think = false, wrap_now = false;
            std::vector<int32_t> wrap_toks;
            if (r.think_room && r.think_end >= 0 && r.logprobs < 0) {
                think_budget = max_new >= 1024 ? max_new - std::min(std::max(512, max_new / 4), max_new / 2) : 0;
                if (r.think_max > 0) think_budget = think_budget ? std::min(think_budget, r.think_max) : r.think_max;
                in_think = r.think_open;
                if (think_budget > 0) {   // as the slots do: the sentence as plain text, then </think>
                    wrap_toks = tx->tokenize("\n\n" + r.think_msg + "\n", false, false);
                    // Flint's template puts the answer right after </think> (Qwen's puts "\n\n"): nothing more, or the
                    // reply would start with a blank text (beside a tool call too)
                    for (int32_t t : tx->tokenize("</think>", false, true)) wrap_toks.push_back(t);
                }
            }
            // the sampler's token for a logits row (the tool grammar's pick when it refuses the plain one)
            auto pick = [&]() {
                int32_t y = smp.sample(lg.data());
                if (!smp.allowed(y)) y = smp.sample_allowed(lg.data(), y);
                return y;
            };
            // the reply takes token y (picked on lg): false when it ends there (out.finish set)
            auto emit = [&](int32_t y) {
                smp.accept(y);
                fs_.tok(y);
                if (tx->is_eog(y)) { out.finish = "stop"; return false; }
                if (r.logprobs >= 0) out.lps.push_back(token_logprob(lg.data(), (int) lg.size(), y, r.logprobs));
                out.text += tx->piece(y, std::binary_search(r.keep.begin(), r.keep.end(), y));
                ++out.n_gen;
                for (auto & s : r.stop) {
                    const size_t from = out.text.size() > s.size() + 64 ? out.text.size() - s.size() - 64 : 0;
                    const size_t p = s.empty() ? std::string::npos : out.text.find(s, from);
                    if (p != std::string::npos) { out.text.resize(p); out.stop_word = s; out.finish = "stop"; return false; }
                }
                if (out.n_gen >= max_new) return false;
                if (think_budget > 0) {
                    if (y == r.think_end) in_think = false;
                    else if (y == r.think_start) in_think = true;
                    else if (in_think) ++n_think;
                    if (in_think && n_think >= think_budget && utf8_ok(out.text) == out.text.size()) wrap_now = true;
                }
                const size_t safe = utf8_ok(out.text.substr(0, out.text.size() - std::min(out.text.size(), maxstop ? maxstop - 1 : 0)));
                if (!on_text(out.text.substr(0, safe), false)) { out.finish = "cancelled"; return false; }
                return true;
            };
            // speculative (fs_.dmax > 0): the pending token and the drafts copied from the context (flint_spec.h) in one
            // forward; each row's pick is taken as one token a step would, while it is the next draft. Same text.
            int32_t y = max_new > 0 ? pick() : 0;
            // the thinking reached its budget (wrap_now): the tokens not yet in the cache (pre), the closing sentence and
            // </think> in one forward, then the answer's first token. false: no room left, the reply goes on as it was
            auto close_think = [&](const int32_t * pre, int npre) {
                wrap_now = false;
                const int k = (int) wrap_toks.size();
                if (k == 0 || max_new - out.n_gen - k < 1) { think_budget = 0; return false; }
                fprintf(stderr, "g9-server: Flint: thinking closed at %d tokens, %d left for the answer\n", n_think, max_new - out.n_gen - k);
                think_budget = 0; in_think = false;
                // the pending token first, as a decode step: the cache is then the one a draft's verify row leaves (the same
                // arithmetic), so the text is the same with and without drafts
                for (int i = 0; i < npre; ++i) { m.decode(pre[i]); cur_.push_back(pre[i]); }
                const std::vector<int32_t> & v = wrap_toks;
                for (int32_t t : wrap_toks) {
                    smp.accept(t);
                    fs_.tok(t);
                    out.text += tx->piece(t, std::binary_search(r.keep.begin(), r.keep.end(), t));
                    ++out.n_gen;
                }
                for (int a = 0; a < (int) v.size();) { const int n = std::min(m.n_ubatch(), (int) v.size() - a); m.forward(&v[a], n, false); a += n; }
                cur_.insert(cur_.end(), v.begin(), v.end());
                m.logits_to_host(lg.data());
                y = pick();
                return true;
            };
            long spec_drafts = 0, spec_kept = 0;
            fs_.begin();
            for (bool more = max_new > 0; more;) {
                if (!emit(y)) break;
                if (wrap_now && close_think(&y, 1)) continue;
                int32_t dr[8], rows[8];
                int nd = 0;
                if (fs_.dmax > 0) {
                    cur_.push_back(y);   // the text so far for the lookup (the pending token's cache row comes below)
                    nd = fs_.choose(dr, std::min({fs_.find(cur_.data(), (int) cur_.size(), dr), max_new - out.n_gen, m.verify_rows(fs_.dmax + 1) - 1}));
                    cur_.pop_back();
                }
                const auto ta = clk::now();
                if (nd <= 0) {
                    m.decode(y);
                    cur_.push_back(y);
                    m.logits_to_host(lg.data());
                    y = pick();
                    if (fs_.dmax > 0) fs_.time(0, std::chrono::duration<double, std::milli>(clk::now() - ta).count());
                    continue;
                }
                rows[0] = y;
                std::copy(dr, dr + nd, rows + 1);
                const int p0 = m.n_past();
                m.forward(rows, nd + 1, true);
                int j = 0;
                for (;;) {
                    m.logits_to_host(lg.data(), j);
                    const int32_t u = pick();
                    if (j < nd && u == dr[j]) {   // the draft is the sampler's own pick
                        ++j;
                        if (!emit(u)) { more = false; break; }
                        if (wrap_now) break;
                        continue;
                    }
                    y = u;
                    break;
                }
                cur_.insert(cur_.end(), rows, rows + j + 1);   // the cache keeps the pending token and the drafts taken
                m.set_n_past(p0 + j + 1);
                spec_drafts += nd; spec_kept += j;
                fs_.seen(nd, j);
                if (more && wrap_now) {   // on a draft: its row is in the cache; with no room left, the next token from its row
                    if (!close_think(nullptr, 0)) { m.logits_to_host(lg.data(), j); y = pick(); }
                    continue;
                }
                if (more) fs_.time(nd, std::chrono::duration<double, std::milli>(clk::now() - ta).count());
            }
            if (spec_drafts > 0) fprintf(stderr, "g9-server: Flint drafts %ld, kept %ld (%.0f %%)\n", spec_drafts, spec_kept, 100.0 * spec_kept / spec_drafts);
            out.t_gen = std::chrono::duration<double>(clk::now() - t1).count();
        } catch (const ReadGone &) {
            if (m.n_past() == (int) cur_.size() && cur_.size() > L) {
                ck_->save(cur_, m.stream(), "");
                G9_CK(hipStreamSynchronize(m.stream()));
                fprintf(stderr, "g9-server: the client left while its prompt was read: the %zu tokens read so far are kept\n", cur_.size());
            } else { m.reset(); cur_.clear(); }
            out.finish = "cancelled";
            out.t_prompt = std::chrono::duration<double>(clk::now() - t0).count();
        } catch (...) {
            m.reset(); cur_.clear();
            throw;
        }
        fprintf(stderr, "g9-server: prompt %d (%d reused) %.2f s, %d generated (%s), %.1f tok/s\n", out.n_prompt, out.n_reused, out.t_prompt,
                out.n_gen, out.finish.c_str(), out.t_gen > 0 ? out.n_gen / out.t_gen : 0.0);
        on_text(out.text, true);
        return out;
    }
private:
    GGUFFile f_;
    ModelConfig mc_;
    std::unique_ptr<Flint> m_;
    FlintSpec fs_;
    // G9_FLINT_SPEC default 7, the draft count chosen a step by expected tokens a ms (MI50 UD-Q4, greedy 400 tokens, same
    // text: proofreading 122 -> 220 tok/s, rewrite 122 -> 134, story 132 -> 132; proofreading at depth 8K 110 -> 167, 32K 93 -> 123)
    static constexpr int FLINT_SPEC_DEFAULT = 7;
    std::unique_ptr<CheckpointStore> ck_;
    std::vector<int32_t> cur_;   // the tokens the state holds
    int n_ctx_;
    int dev_ = 0;
    std::mutex mu_;
};

// NemoChonk-Nano-95B (arch "nemochonk"): single-slot engine, one card or a trunk tensor-split over several, bundled MXFP4 HBM2/GTT
// ExpCache + dynamic LFU promotion, batched prefill (Gemm + grouped B=8 pk_vperm), and HIP-graphed decode. Lossless speculative
// decoding (--mtp 0: off): drafts copied from the context and from earlier replies (NgramStack, G9_LOOKUP=0: none) or, without a
// match, made by the MTP block (--mtp-file, or found next to the model), all checked by NemoChonk::verify_n.
// The GDP states cannot go back, so a prompt that leaves the text the state holds restarts from a checkpoint (NemoChonk::state_regions,
// in host RAM: the expert cache has the VRAM; G9_CKPT_HOST_MB in all, 0: none). As with the other engines:
//   - at a prompt's end, before its last token, which is then read on its own for the logits (they are not in a checkpoint).
//     Prompts of G9_NEMO_CKPT_MIN (256) tokens or more; shorter ones are read as without checkpoints
//   - --sys-checkpoint: also where the system prompt and tools end; --edit-checkpoint: also 128 - 255 tokens before the prompt's end
//   - --chat-resume MB: a conversation the state leaves goes to host RAM with its KV rows, an archive a card (a ConvArchive copies on
//     one stream), and a later request that goes on with it gets both back
class NemoEngine : public GenEngine {
public:
    // fo: the memory options the fit check counted; mtp_d: the MTP block's drafts a cycle (0 without one)
    NemoEngine(const std::string & path, int n_ctx, const FitNemoOpts & fo, int mtp_d)
        : lookup_(fo.spec_max > 1 && lookup_on()), mtp_d_(mtp_d), n_ctx_(n_ctx) {
        tx = std::make_unique<Text>(path);
        f_.open(path);
        mc_ = load_config(f_);
        NemoOptions o;
        o.n_ctx = n_ctx;
        o.n_ubatch = fit_nemo_ubatch();   // G9_NEMO_UB, as the fit check
        o.kv_type = fo.kv;
        o.spec_max = fo.spec_max;
        o.mtp_path = fo.mtp_path;
        stop_.init(joint_on);
        m_ = std::make_unique<NemoChonk>(f_, mc_.nemo, o);
        if (lookup_) {
            repo_idx_ = g9_build_repo_index(*tx);
            if (repo_idx_) stack_.set_repo_index(repo_idx_.get());
        }
        G9_CK(hipStreamGetDevice(m_->stream(0), &home_));
        init_ckpt();
        warmup();
    }
    static bool lookup_on() { return SpecCtl::envi("G9_LOOKUP", 1) != 0; }
    // G9_WARMUP (default 1; --no-warmup): at load, one prefill chunk, a decode step (its HIP graphs are captured) and the
    // device top-1, with drafts also the usual widths of verify_n and an MTP draft, then reset. The kernels, rocBLAS and the
    // GEMM's buffers (the 640 MiB the expert cache leaves free) are set up here, so a card too full for them fails at load and
    // not at the first request
    void warmup() {
        if (getenv("G9_WARMUP") && atoi(getenv("G9_WARMUP")) == 0) return;
        const auto t0 = clk::now();
        NemoChonk & m = *m_;
        const int n = std::min(m.n_ubatch(), n_ctx_ - 1);   // and a row for the decode step
        if (n < 1) return;
        std::vector<int32_t> w(n);
        for (int i = 0; i < n; ++i) w[i] = (int32_t) ((1000 + (int64_t) i * 7 % 997) % m.n_vocab());
        reset_state();
        m.forward(w.data(), n, true);
        std::vector<float> lg(m.n_vocab());
        m.logits_to_host(lg.data());
        m.decode(w[0]);
        int32_t id = 0;
        float v = 0;
        m.topk_to_host(1, &id, &v);   // waits for every card
        for (const int K : {mtp_d_ + 1, LK_FIRST + 1, m.spec_max()}) {
            if (K < 2 || K > std::min(m.spec_max(), n) || m.n_past() + K > n_ctx_) continue;
            int32_t t[NEMO_SPEC_COLS];
            if (mtp_d_ > 0) m.mtp_draft(id, mtp_d_, t, nullptr);
            m.verify_n(w.data(), K);
            m.verify_argmax(t);
            m.commit_verify(1);   // and the rewind of the rejected ones
            m.topk_to_host(1, &id, &v);
        }
        reset_state();
        fprintf(stderr, "g9-server: warm-up %.2f s (--no-warmup skips)\n", std::chrono::duration<double>(clk::now() - t0).count());
    }
    int n_slots() const override { return 1; }
    int n_embd() const override { return mc_.nemo.n_embd; }
    GenOut generate(const std::vector<int32_t> & T, const GenReq & r, const std::function<bool(const std::string &, bool)> & on_text) override {
        if (T.empty()) throw std::runtime_error("empty prompt");
        if ((int) T.size() + 8 > n_ctx_) throw std::runtime_error("prompt longer than the context (" + std::to_string(n_ctx_) + ")");
        if (!r.imgs.empty()) throw std::runtime_error("NemoChonk takes text only");
        LookupIndex alt;   // the prompt's numbered lines without their numbers
        if (lookup_) alt.extend(lookup_strip(*tx, T));
        const auto gone = [&] { return r.gone && r.gone->load(std::memory_order_relaxed); };
        std::lock_guard<std::mutex> lk(mu_);
        NemoChonk & m = *m_;
        GenOut out;
        const int N = (int) T.size();
        out.n_prompt = N;
        if (gone()) {   // the client left while the request waited: the state stays as it is for the next one
            out.finish = "cancelled";
            fprintf(stderr, "g9-server: the client left before its request began (%d prompt tokens)\n", N);
            on_text(out.text, true);
            return out;
        }
        auto t0 = clk::now();
        struct OnCard {   // pinned memory is taken on the model's card; the HTTP thread gets its own back
            int prev = 0;
            explicit OnCard(int dev) { G9_CK(hipGetDevice(&prev)); G9_CK(hipSetDevice(dev)); }
            ~OnCard() { (void) hipSetDevice(prev); }
        } on_card(home_);
        try {
            const int L = (int) reuse(T);   // at most N - 1: the last token is always read, for the logits
            out.n_reused = L;
            // T[a .. e) into the state in chunks (batched); logits only after the prompt's last token
            const auto feed = [&](int a, int e) {
                while (a < e) {
                    const int n = std::min(m.n_ubatch(), e - a);
                    m.forward(&T[a], n, a + n == N);
                    cur_.insert(cur_.end(), T.begin() + a, T.begin() + a + n);
                    a += n;
                    if (a < N && gone()) throw ReadGone();
                }
            };
            if (ck_ && N - 1 >= ck_min_ && L < N - 1) {
                ck_->prefill(T, L, m.stream(), feed, [&] { m.prepare_checkpoint(); }, {}, sys_checkpoint ? r.sys_end : 0, edit_checkpoint);
                feed(N - 1, N);
            } else feed(L, N);
            if (lookup_) {   // the drafts only: what the slot's text and the earlier replies hold
                ix_.sync(cur_);
                stack_.begin_reply(cur_, alt.tok);
            }
            Sampler smp(r.sp, m.n_vocab());
            if (r.grammar) smp.set_tool_grammar(*tx, *r.grammar);
            smp.begin_reply();

            const int tkK = (r.logprobs < 0 && !r.grammar) ? smp.topk_needed() : 0;
            std::vector<float> lg(tkK > 0 ? 0 : m.n_vocab());
            std::vector<int32_t> ki(std::max(1, tkK));
            std::vector<float> kv(std::max(1, tkK));
            // the sampler's own draw from the current logits, or (row >= 0) from that row of the last verify_n: the same numbers
            auto pick = [&](int row = -1) -> int32_t {
                if (tkK > 0) {
                    if (row < 0) m.topk_to_host(tkK, ki.data(), kv.data()); else m.verify_topk_to_host(row, tkK, ki.data(), kv.data());
                    return tkK == 1 ? ki[0] : smp.sample_topk(ki.data(), kv.data(), tkK);
                }
                if (row < 0) m.logits_to_host(lg.data()); else m.verify_logits_to_host(row, lg.data());
                int32_t y = smp.sample(lg.data());
                if (!smp.allowed(y)) y = smp.sample_allowed(lg.data(), y);
                return y;
            };

            const int max_new = std::min(r.max_tokens, n_ctx_ - N - 8);
            int think_budget = 0, n_think = 0;
            bool in_think = false, wrap_now = false;
            std::vector<int32_t> wrap_toks;
            if (r.think_room && r.think_end >= 0 && r.logprobs < 0) {
                think_budget = max_new >= 1024 ? max_new - std::min(std::max(512, max_new / 4), max_new / 2) : 0;
                if (r.think_max > 0) think_budget = think_budget ? std::min(think_budget, r.think_max) : r.think_max;
                in_think = r.think_open;
                if (think_budget > 0) {
                    wrap_toks = tx->tokenize("\n\n" + r.think_msg + "\n", false, false);
                    wrap_toks.push_back(r.think_end);
                }
            }
            int32_t y = max_new > 0 ? pick() : 0;   // the pending token: in the reply, not in the state yet
            auto t1 = clk::now();
            out.t_prompt = std::chrono::duration<double>(t1 - t0).count();
            size_t maxstop = 0;
            for (auto & s : r.stop) maxstop = std::max(maxstop, s.size());
            out.finish = "length";

            // the state took these tokens
            auto took = [&](const int32_t * t, int n) {
                cur_.insert(cur_.end(), t, t + n);
                if (!lookup_) return;
                for (int i = 0; i < n; ++i) ix_.push(t[i]);
                stack_.observe_tokens(t, n);
            };
            // the reply takes token t: false when it ends there (out.finish set)
            auto emit = [&](int32_t t) {
                smp.accept(t);
                if (tx->is_eog(t)) { out.finish = "stop"; return false; }
                if (r.logprobs >= 0) out.lps.push_back(token_logprob(lg.data(), (int) lg.size(), t, r.logprobs));
                out.text += tx->piece(t, std::binary_search(r.keep.begin(), r.keep.end(), t));
                ++out.n_gen;
                for (auto & s : r.stop) {
                    const size_t from = out.text.size() > s.size() + 64 ? out.text.size() - s.size() - 64 : 0;
                    const size_t p = s.empty() ? std::string::npos : out.text.find(s, from);
                    if (p != std::string::npos) { out.text.resize(p); out.stop_word = s; out.finish = "stop"; return false; }
                }
                if (think_budget > 0) {
                    if (t == r.think_end) in_think = false;
                    else if (t == r.think_start) in_think = true;
                    else if (in_think) ++n_think;
                    if (in_think && n_think >= think_budget && utf8_ok(out.text) == out.text.size()) wrap_now = true;
                }
                const size_t safe = utf8_ok(out.text.substr(0, out.text.size() - std::min(out.text.size(), maxstop ? maxstop - 1 : 0)));
                if (!on_text(out.text.substr(0, safe), false)) { out.finish = "cancelled"; return false; }
                if (out.n_gen >= max_new) return false;
                if (gone()) { out.finish = "cancelled"; return false; }   // not streamed: on_text never says the client left
                return true;
            };
            // the thinking reached its budget: y as a decode step, the closing sentence and </think> in one forward, then the
            // answer's first token in y. false: no room left, the reply goes on as it was
            auto close_think = [&]() {
                wrap_now = false;
                const int k = (int) wrap_toks.size();
                const bool room = k > 0 && max_new - out.n_gen - k >= 1 && m.n_past() + 1 + k + 8 <= n_ctx_;
                think_budget = 0;
                if (!room) return false;
                fprintf(stderr, "g9-server: NemoChonk: thinking closed at %d tokens, %d left for the answer\n", n_think, max_new - out.n_gen - k);
                in_think = false;
                m.decode(y);
                took(&y, 1);
                for (int32_t t : wrap_toks) {
                    smp.accept(t);
                    out.text += tx->piece(t, std::binary_search(r.keep.begin(), r.keep.end(), t));
                    ++out.n_gen;
                }
                m.forward(wrap_toks.data(), k, true);
                took(wrap_toks.data(), k);
                y = pick();
                return true;
            };

            // A cycle: y and its drafts in one verify_n, whose row i is decode()'s logits after the tokens up to i, by bits. The
            // sampler draws from row after row as plain decode would, and a draft is kept while it is that very draw: the same
            // text at any temperature and seed, with penalties and the tool grammar too. Wave 24 Track B re-enables speculation
            // under non-lazy grammars (response_format, tool_choice:required) when G9_GRAMMAR_JUMP=1 or G9_GRAMMAR_FILTER=1.
            const bool spec = m.spec_max() > 1 && r.logprobs < 0 &&
                              g9_grammar_allow_spec(r.grammar != nullptr, r.grammar ? r.grammar->grammar_lazy : true);
            g9_grammar_stats gstats;
            long lk_n = 0, lk_dr = 0, lk_acc = 0, mt_n = 0, mt_dr = 0, mt_acc = 0;
            bool run = false;   // the last cycle kept all of a lookup's drafts
            bool more = max_new > 0 && emit(y);
            while (more) {
                if (wrap_now && close_think()) { more = emit(y); continue; }
                const auto ta = clk::now();
                int32_t t[NEMO_SPEC_COLS], am[NEMO_SPEC_COLS];
                t[0] = y;
                Drafts d;
                if (const int room = spec ? std::min(m.spec_max(), max_new - out.n_gen) - 1 : 0; room > 0) {
                    // Wave 26 Track F: forced-span grammar jump (>= 2 tokens) skips HBM2/MTP/lookup draft passes completely.
                    bool jumped = false;
                    if (room >= 2 && g9_grammar_spec_enabled() && smp.constrained()) {
                        const g9_grammar_stats gs0 = gstats;
                        const int gj = g9_grammar_try_jump(smp, t + 1, room, 2, &gstats);
                        g9_met_record_grammar(gs0, gstats);
                        if (gj >= 2) { d.n = gj; d.lookup = false; d.bucket = -1; jumped = true; }
                    }
                    if (!jumped) {
                        d = draft(alt, t, room, run);
                        if (g9_grammar_spec_enabled() && smp.constrained()) {
                            bool from_g = false;
                            const g9_grammar_stats gs0 = gstats;
                            d.n = g9_grammar_augment_drafts(smp, t + 1, d.n, room, &gstats, &from_g);
                            g9_met_record_grammar(gs0, gstats);
                            if (from_g) { d.lookup = false; d.bucket = -1; }
                        }
                    }
                }
                const int pos = m.n_past();
                int a = 0;   // drafts kept
                if (d.n == 0) {
                    m.decode(y);
                    took(&y, 1);
                    y = pick();
                    more = emit(y);
                } else {
                    m.verify_n(t, d.n + 1);
                    if (tkK == 1) m.verify_argmax(am);
                    for (;; ++a) {
                        y = tkK == 1 ? am[a] : pick(a);
                        const bool held = a < d.n && y == t[a + 1];
                        more = emit(y);
                        if (!held || !more || wrap_now) break;
                    }
                    // y stays pending, as after a plain step, also when it is a draft that ended the reply or the thinking
                    m.commit_verify(a + 1);
                    took(t, a + 1);
                    ++out.cycles; out.accepted += a;
                    if (d.lookup) { ++lk_n; lk_dr += d.n; lk_acc += a; } else { ++mt_n; mt_dr += d.n; mt_acc += a; }
                }
                run = d.lookup && a == d.n;
                if (d.bucket >= 0 && more && timed(pos, d.n + 1)) lkc_.seen(d.bucket, d.lookup, a + 1, std::chrono::duration<double, std::milli>(clk::now() - ta).count());
            }
            if (lk_n + mt_n) fprintf(stderr, "g9-server: NemoChonk drafts: lookup %ld of %ld kept in %ld cycles, MTP %ld of %ld in %ld\n", lk_acc, lk_dr, lk_n, mt_acc, mt_dr, mt_n);
            gstats.log("g9-server: NemoChonk");
            out.t_gen = std::chrono::duration<double>(clk::now() - t1).count();
        } catch (const ReadGone &) {   // between two chunks: the state holds exactly cur_, a retry goes on from here
            fprintf(stderr, "g9-server: the client left while its prompt was read: the %zu tokens read so far are kept\n", cur_.size());
            out.finish = "cancelled";
            out.t_prompt = std::chrono::duration<double>(clk::now() - t0).count();
        } catch (...) {   // the state is unknown. The reset can throw too (a cross-card timeout stands): the first error is the one to report
            try { reset_state(); } catch (const std::exception & e) { fprintf(stderr, "g9-server: NemoChonk: reset after an error failed: %s\n", e.what()); }
            throw;
        }
        fprintf(stderr, "g9-server: prompt %d (%d reused) %.2f s, %d generated (%s), %.1f tok/s\n", out.n_prompt, out.n_reused, out.t_prompt,
                out.n_gen, out.finish.c_str(), out.t_gen > 0 ? out.n_gen / out.t_gen : 0.0);
        on_text(out.text, true);
        return out;
    }
private:
    static constexpr int LK_FIRST = 7;    // the most copied tokens a cycle checks, unless the last cycle's all held and ..
    static constexpr int LK_WIDE = 24;    // .. the match is this long (a file written back): then spec_max - 1
    struct Drafts { int n = 0, bucket = -1; bool lookup = false; };   // bucket: LookupCtl's, of the match on offer (-1: none)
    // this cycle's drafts after t[0] (pending; the state holds cur_) into t[1 ..], at most room. A copy when there is a match and
    // copies of such lengths have been the faster choice (LookupCtl), else the MTP block's, as many as are likely to hold
    Drafts draft(const LookupIndex & alt, int32_t * t, int room, bool run) {
        Drafts d;
        if (lookup_) {
            const int n = (int) cur_.size() + 1, wide = std::min(room, m_->spec_max() - 1);
            int c = 0;
            const int len = stack_.offer_stacked(ix_, alt, [&](int i) { return i < n - 1 ? cur_[i] : t[0]; }, n, t + 1, wide, c);
            if (!run || len < LK_WIDE) c = std::min(c, LK_FIRST);
            if (len > 0 && c > 0) {
                d.bucket = LookupCtl::bucket(len);
                if (lkc_.pick(d.bucket)) { d.n = c; d.lookup = true; return d; }
            }
        }
        // Wave 24 Track D + Wave 26 Track F: opt-in HBM2-only self-speculation / compound HBM2-MTP3 burst in server mode
        if (m_->hbm_mtp_enabled()) {
            const int k_want = std::min(room, std::max(1, m_->hbm_draft_cfg().draft_k));
            std::vector<int32_t> hb;
            const int got = m_->draft_hbm_mtp_burst(t[0], k_want, hb);
            if (got > 0) {
                for (int i = 0; i < got; ++i) t[i + 1] = hb[i];
                d.n = got;
                return d;
            }
        } else if (m_->hbm_draft_enabled()) {
            const int k_want = std::min(room, std::max(1, m_->hbm_draft_cfg().draft_k));
            std::vector<int32_t> hb;
            const int got = m_->draft_hbm_burst(t[0], k_want, hb);
            if (got > 0) {
                for (int i = 0; i < got; ++i) t[i + 1] = hb[i];
                d.n = got;
                return d;
            }
        }
        if (mtp_d_ < 1) return d;
        float lead[NEMO_SPEC_COLS];
        const int got = m_->mtp_draft(t[0], std::min(room, mtp_d_), t + 1, lead);
        for (int go = 2; d.n < got && go == 2;) {   // 0: leave it out, 1: the last one, 2: go on
            go = stop_.on ? stop_.see(d.n, lead[d.n]) : lead[d.n] >= mtp_gap ? 2 : 1;
            d.n += go > 0;
        }
        return d;
    }
    // may a cycle of K columns from position pos be timed: not the first one of its kind, which captures its HIP graph
    bool timed(int pos, int K) {
        const uint64_t bit = 1ull << (K + (pos + K > mc_.nemo.idx_topk ? 32 : 0));
        const bool seen = timed_ & bit;
        timed_ |= bit;
        return seen;
    }
    // cur_ and the model back to empty, and no checkpoint: the KV rows may be anything after an error, and are about to be written
    // over otherwise. A reset that throws leaves dirty_ set, so nothing is reused until one succeeds
    void reset_state() {
        cur_.clear();
        if (ck_) ck_->clear();
        dirty_ = true;
        m_->reset();
        dirty_ = false;
    }

    // ---- checkpoints and chat resume
    void init_ckpt() {
        NemoChonk & m = *m_;
        if (const char * e = getenv("G9_NEMO_CKPT_MIN")) ck_min_ = std::max(1, atoi(e));
        size_t all = 0;
        std::vector<size_t> bytes;
        for (int k = 0; k < m.n_cards(); ++k) {
            part_.push_back(m.state_regions(k));
            size_t b = 0;
            for (auto & x : part_.back()) b += x.bytes;
            bytes.push_back(b); part_at_.push_back(all);
            all += b;
        }
        if (ckpt_host_bytes() >= all) {
            ck_ = std::make_unique<CheckpointStore>(m.state_regions(), 0, ckpt_host_bytes());
            fprintf(stderr, "g9-server: NemoChonk: %.0f MB a checkpoint (host RAM)%s%s\n", all / 1048576.0,
                    sys_checkpoint ? ", one where the system prompt ends" : "", edit_checkpoint ? ", one before the last message's end" : "");
        } else fprintf(stderr, "g9-server: NemoChonk: no checkpoints: G9_CKPT_HOST_MB has no room for one (%.0f MB)%s\n", all / 1048576.0,
                       sys_checkpoint || edit_checkpoint ? "; --sys-checkpoint and --edit-checkpoint need them" : "");
        if (chat_resume_mb > 0) {
            for (size_t b : bytes) arch_.push_back(std::make_unique<ConvArchive>((chat_resume_mb << 20) / bytes.size(), b));
            fprintf(stderr, "g9-server: NemoChonk: chat resume: up to %zu MB of host RAM\n", chat_resume_mb);
        }
    }
    // the state, and cur_, to the longest part of T that can be had, at most all but its last token: what they hold already, a
    // checkpoint of it, or a kept conversation. Its length. The rows past it are about to be written over
    size_t reuse(const std::vector<int32_t> & T) {
        NemoChonk & m = *m_;
        if (dirty_ || m.n_past() != (int) cur_.size()) reset_state();
        size_t L = 0;
        while (L < cur_.size() && L < T.size() && cur_[L] == T[L]) ++L;
        L = std::min(L, T.size() - 1);
        if (L < cur_.size()) archive(L);
        if (!resume(T, L) && L < cur_.size()) {
            const std::vector<int32_t> pre(T.begin(), T.begin() + L);
            L = ck_ ? ck_->restore_longest(pre, m.stream()) : 0;
            if (L > 0) { m.set_restored((int) L); cur_.assign(T.begin(), T.begin() + L); }
            else reset_state();
        }
        if (ck_) ck_->drop_after(L);
        return L;
    }
    // chat resume (as Glimmer's): the conversation the state holds, past `keep` tokens about to be written over. Its checkpoints
    // there and the state itself, with the KV rows; each card's part in its own archive
    void archive(size_t keep) {
        if (arch_.empty()) return;
        NemoChonk & m = *m_;
        // two tokens or more: a sequence of one has no MTP rows to keep (seq_regions), and load() wants the same regions as put()
        const size_t lim = cur_.size(), least = keep + (size_t) std::max(2, chat_resume_min);
        if (lim < least) return;
        std::vector<std::vector<ConvArchive::Point>> pts(arch_.size());
        size_t n = 0;
        if (ck_) ck_->each_prefix_of(cur_, least - 1, lim, [&](size_t k, const void * p, bool host) {
            for (size_t c = 0; c < pts.size(); ++c) pts[c].push_back({k, (const uint8_t *) p + part_at_[c], host});
            n = std::max(n, k);
        });
        m.prepare_checkpoint();
        if (n < lim) { for (auto & p : pts) p.push_back({lim, nullptr, false}); n = lim; }
        const auto ta = clk::now();
        bool ok = true;
        size_t used = 0;
        for (size_t c = 0; c < arch_.size() && ok; ++c) ok = arch_[c]->put(cur_, m.seq_regions((int) c, (int) n), pts[c], m.stream((int) c), part_[c]);
        for (auto & a : arch_) used += a->bytes_used();
        fprintf(stderr, "g9-server: NemoChonk: chat resume: %s %zu tokens (%zu states) in %.1f ms; %zu kept, %.0f MB\n", ok ? "kept" : "could not keep", n,
                pts[0].size(), std::chrono::duration<double, std::milli>(clk::now() - ta).count(), arch_[0]->entries(), used / 1048576.0);
    }
    // a kept conversation that covers more of T than the state's L tokens, or the longest checkpoint below them; L: what is held then
    bool resume(const std::vector<int32_t> & T, size_t & L) {
        if (arch_.empty()) return false;
        NemoChonk & m = *m_;
        const size_t have = L == cur_.size() ? L : ck_ ? ck_->longest(std::vector<int32_t>(T.begin(), T.begin() + L)) : 0;
        std::vector<ConvArchive::Ref> ref(arch_.size());
        size_t n = T.size() - 1;
        for (size_t want = 0; n > 0 && n != want;) {   // the longest every card has
            want = n;
            for (size_t c = 0; c < arch_.size() && n > 0; ++c) n = arch_[c]->find(T, n, ref[c]);
        }
        if (n <= have) return false;
        const auto ta = clk::now();
        for (size_t c = 0; c < arch_.size(); ++c) arch_[c]->load(ref[c], m.seq_regions((int) c, (int) n), part_[c], m.stream((int) c));
        m.set_restored((int) n);
        cur_.assign(T.begin(), T.begin() + n);
        if (ck_) {
            ck_->clear();   // taken over the rows just replaced
            m.prepare_checkpoint();
            ck_->save(cur_, m.stream());
        }
        L = n;
        fprintf(stderr, "g9-server: NemoChonk: chat resume: %zu tokens restored from host RAM in %.1f ms\n", n,
                std::chrono::duration<double, std::milli>(clk::now() - ta).count());
        return true;
    }
    GGUFFile f_;
    ModelConfig mc_;
    std::unique_ptr<NemoChonk> m_;
    int home_ = 0;               // its first card
    std::vector<int32_t> cur_;   // the tokens the state holds
    std::unique_ptr<CheckpointStore> ck_;              // null: no room for one
    std::vector<std::unique_ptr<ConvArchive>> arch_;   // --chat-resume: one a card, else empty
    std::vector<std::vector<StateRegion>> part_;       // a checkpoint's regions, by card
    std::vector<size_t> part_at_;                      // where each card's begin in its bytes
    int ck_min_ = 256;           // G9_NEMO_CKPT_MIN
    bool dirty_ = false;
    bool lookup_ = false;        // copied drafts
    int mtp_d_ = 0;              // the MTP block's drafts a cycle at most
    LookupIndex ix_;             // cur_, for the lookups
    NgramStack stack_;           // the copies, and what earlier replies held (host RAM)
    std::shared_ptr<RepoNgramIndex> repo_idx_;
    LookupCtl lkc_;              // copies or not, by measured rate, over all replies
    DraftStop stop_;
    uint64_t timed_ = 0;
    int n_ctx_;
    std::mutex mu_;
};

// Inkling 2 Mini with --slots N > 1: Engine's scheduler for Inkling. One engine thread owns the GPU: a new request takes
// the idle slot sharing the longest prefix with its prompt (else the least recently used), restores that slot's longest
// checkpoint if needed and prefills the rest (the other slots wait for it); then every step the active slots decode
// together (Inkling::decode_batch, one graph a batch size). Per token the reply rules of InkEngine (control-token text,
// stop strings in text blocks only, the forced tool block, the grammar's pick among allowed tokens). Greedy runs from
// the device top-1 of each row (no greedy chain: that is the single-slot InkEngine's).
class InkSlots : public GenEngine {
public:
    InkSlots(const std::string & path, int n_ctx, bool kv_q8, int n_slots, int dev = 0) : n_ctx_(n_ctx), dev_(dev) {
        tx = std::make_unique<Text>(path);
        G9_CK(hipSetDevice(dev));
        f_.open(path);
        mc_ = load_config(f_);
        InkOptions o; o.n_ctx = n_ctx; o.kv_q8 = kv_q8; o.n_slots = std::max(2, std::min(8, n_slots));
        if (getenv("G9_INK_UB")) o.n_ubatch = atoi(getenv("G9_INK_UB"));
        m_ = std::make_unique<Inkling>(f_, mc_.ink, o);
        S_.resize(m_->n_slots());
        const int nv = ckpt_vram_per_slot((int) S_.size());
        for (int s = 0; s < (int) S_.size(); ++s) {   // a store a slot (each slot's state keeps its addresses)
            m_->use_slot(s);
            S_[s].ck = std::make_unique<CheckpointStore>(m_->state_regions(), nv, ckpt_host_bytes() / S_.size());
        }
        m_->use_slot(0);
        warmup();
        th_ = std::thread([this] { G9_CK(hipSetDevice(dev_)); loop(); });
    }
    ~InkSlots() {
        { std::lock_guard<std::mutex> lk(qm_); stop_ = true; }
        qcv_.notify_all();
        if (th_.joinable()) th_.join();
    }
    // G9_WARMUP (default 1): a dummy prompt through slot 0, then one batched step of each size 2 .. N (their graphs
    // captured at load), then every slot reset
    void warmup() {
        if (getenv("G9_WARMUP") && atoi(getenv("G9_WARMUP")) == 0) return;
        const auto t0 = clk::now();
        Inkling & m = *m_;
        const int n = std::min(m.n_ubatch() + 160, n_ctx_ - 64);
        if (n < 2) return;
        std::vector<int32_t> w(n);
        for (int i = 0; i < n; ++i) w[i] = 1000 + (int32_t) ((int64_t) i * 7 % 997);
        m.use_slot(0); m.reset();
        for (int a = 0; a < n;) { const int k = std::min(m.n_ubatch(), n - a); m.forward(&w[a], k, false); a += k; }
        std::vector<int> sl, tk;
        for (int s = 0; s < (int) S_.size(); ++s) { sl.push_back(s); tk.push_back(w[s]); }
        for (int B = 2; B <= (int) S_.size(); ++B) m.decode_batch(sl.data(), tk.data(), B);
        std::vector<int32_t> ki(S_.size()); std::vector<float> kv(S_.size());
        m.topk_rows((int) S_.size(), 1, ki.data(), kv.data());
        for (int s = 0; s < (int) S_.size(); ++s) { m.use_slot(s); m.reset(); }
        m.use_slot(0);
        G9_CK(hipStreamSynchronize(m.stream()));
        fprintf(stderr, "g9-server: warm-up %.2f s (--no-warmup skips)\n", std::chrono::duration<double>(clk::now() - t0).count());
    }
    int n_slots() const override { return (int) S_.size(); }
    int n_embd() const override { return mc_.ink.n_embd; }
    GenOut generate(const std::vector<int32_t> & T, const GenReq & r, const std::function<bool(const std::string &, bool)> & on_text) override {
        if (T.empty()) throw std::runtime_error("empty prompt");
        if ((int) T.size() + 8 > n_ctx_) throw std::runtime_error("prompt longer than the context (" + std::to_string(n_ctx_) + ")");
        auto j = std::make_shared<Job>();
        j->T = T; j->r = r;
        { std::lock_guard<std::mutex> lk(qm_); q_.push_back(j); }
        qcv_.notify_one();
        for (;;) {
            std::string t;
            bool fin;
            {
                std::unique_lock<std::mutex> lk(j->mu);
                j->cv.wait(lk, [&] { return j->fresh || j->fin; });
                t = j->text; fin = j->fin; j->fresh = false;
            }
            if (fin) break;
            if (!j->cancel && !on_text(t, false)) j->cancel = true;
        }
        if (!j->err.empty()) throw std::runtime_error(j->err);
        fprintf(stderr, "g9-server: prompt %d (%d reused) %.2f s, %d generated (%s), %.1f tok/s\n", j->out.n_prompt, j->out.n_reused,
                j->out.t_prompt, j->out.n_gen, j->out.finish.c_str(), j->out.t_gen > 0 ? j->out.n_gen / j->out.t_gen : 0.0);
        on_text(j->out.text, true);
        return j->out;
    }

private:
    struct Slot {
        std::vector<int32_t> cur;          // the tokens the slot's state holds
        std::vector<ImgKey> cur_imgs;      // the image spans it holds (InkEngine's cur_imgs_)
        std::unique_ptr<CheckpointStore> ck;
        std::shared_ptr<Job> job;
        uint64_t used = 0;
        bool done = false, thought = false;
        int32_t y = -1;                    // the last token emitted, not yet fed
        std::unique_ptr<Sampler> smp;
        int max_new = 0, tkK = 0;          // tkK: the device top-K the sampler draws from (0: the full row)
        size_t maxstop = 0;
        clk::time_point t1;
    };

    void publish(Job & j, const std::string & t, bool fin) {
        { std::lock_guard<std::mutex> lk(j.mu); if (fin) j.fin = true; else { j.text = t; j.fresh = true; } }
        j.cv.notify_one();
    }

    // the token for slot S from row b of the last forward / decode_batch (ki / kv: that row's top tkK, when tkK > 0)
    int32_t pick(Slot & S, int b, const int32_t * ki, const float * kv, std::vector<float> & lg) {
        const GenReq & r = S.job->r;
        int32_t y;
        if (S.tkK > 0) y = S.smp->sample_topk(ki, kv, S.tkK);
        else { m_->logits_to_host(lg.data(), b); y = S.smp->sample(lg.data()); }
        if (r.ink_call >= 0 && (y == r.ink_text || (y == r.ink_think && S.thought))) y = r.ink_call;
        if (y == r.ink_think) S.thought = true;
        if (!S.smp->allowed(y)) {   // the grammar refuses it: the sampler's pick among the allowed tokens
            if (S.tkK > 0) m_->logits_to_host(lg.data(), b);
            y = S.smp->sample_allowed(lg.data(), y);
        }
        S.smp->accept(y);
        return y;
    }

    // emit token y for slot S (lg: its row when logprobs are asked); false: the request is done
    bool emit(Slot & S, int32_t y, const std::vector<float> & lg) {
        Job & j = *S.job;
        GenOut & out = j.out;
        const GenReq & r = j.r;
        if (S.done) return false;
        if (j.cancel || j.gone()) { j.cancel = true; out.finish = "cancelled"; S.done = true; return false; }
        if (tx->is_eog(y)) { out.finish = "stop"; S.done = true; return false; }
        if (r.logprobs >= 0) out.lps.push_back(token_logprob(lg.data(), (int) lg.size(), y, r.logprobs));
        const size_t before_piece = out.text.size();
        out.text += tx->piece(y, true);   // Inkling's reply blocks are control tokens (Text::inkling_parse)
        ++out.n_gen;
        // a request's stop string ends the reply in a text block only; the template's own stops ("<|...") anywhere
        static const std::string TXB = "<|content_text|>";
        const size_t tb = out.text.rfind("<|content_");
        const bool in_text = tb != std::string::npos && out.text.compare(tb, TXB.size(), TXB) == 0;
        if (trim_new_stop(out.text, before_piece, r.stop, out.stop_word, in_text ? tb + TXB.size() : std::string::npos)) { out.finish = "stop"; S.done = true; return false; }
        if (out.n_gen >= S.max_new) { out.finish = "length"; S.done = true; return false; }
        const size_t safe = utf8_ok(out.text.substr(0, out.text.size() - std::min(out.text.size(), S.maxstop ? S.maxstop - 1 : 0)));
        publish(j, out.text.substr(0, safe), false);
        return true;
    }

    void finish(int s) {
        Slot & S = S_[s];
        Job & j = *S.job;
        j.out.t_gen = std::chrono::duration<double>(clk::now() - S.t1).count();
        publish(j, "", true);
        S.job.reset();
        S.smp.reset();
        S.used = ++tick_;
    }

    void start(int s) {
        Slot & S = S_[s];
        Job & j = *S.job;
        GenOut & out = j.out;
        const std::vector<int32_t> & T = j.T;
        const GenReq & r = j.r;
        const int N = (int) T.size();
        out.n_prompt = N;
        out.finish = "length";
        S.max_new = std::min(r.max_tokens, n_ctx_ - N - 8);
        S.maxstop = 0;
        for (auto & x : r.stop) S.maxstop = std::max(S.maxstop, x.size());
        S.done = false; S.thought = false;
        for (auto & im : r.imgs) {   // image rows (InkEngine's rules): sequential spans inside the prompt, not its last token
            if (!im.seq || im.ny != 1 || !im.embd) throw std::runtime_error("internal: Inkling takes sequential image rows only");
            if (im.at < 0 || im.at + im.nx >= N) throw std::runtime_error("internal: an image span outside the prompt");
            if ((int) im.embd->size() != im.nx * mc_.ink.n_embd) throw std::runtime_error("internal: image rows are not the decoder width");
            if (im.id.empty()) throw std::runtime_error("internal: an image span without its identity");
        }
        Inkling & m = *m_;
        m.use_slot(s);
        const auto t0 = clk::now();
        // prefix reuse and checkpoints as InkEngine: a span is reused whole (position, rows, image SHA-256) or recomputed
        auto uncut = [&](size_t n) {
            for (auto & im : r.imgs) if ((size_t) im.at < n && n < (size_t) (im.at + im.nx)) return (size_t) im.at;
            return n;
        };
        std::vector<ImgKey> req;
        for (auto & im : r.imgs) req.push_back({im.at, im.nx, im.id});
        size_t L = 0;
        while (L < S.cur.size() && L < T.size() && S.cur[L] == T[L]) ++L;
        L = std::min(L, img_agree(S.cur_imgs, req, L));
        if (!r.imgs.empty()) L = uncut(L);
        if (L < S.cur.size() || L >= (size_t) N || m.n_past() != (int) S.cur.size()) {
            const std::vector<int32_t> pre(T.begin(), T.begin() + std::min<size_t>(L, N - 1));
            size_t rr = S.ck->restore_longest(pre, m.stream(), [&](const std::vector<int32_t> & p, const std::string & id) { return id == img_ident(req, p.size()); });
            if (rr > 0 && uncut(rr) != rr) rr = 0;
            if (rr == 0) m.reset();
            m.set_n_past((int) rr);
            S.cur.assign(T.begin(), T.begin() + rr);
            L = rr;
        }
        if (ckpt_drop_past()) S.ck->drop_after(L);
        S.cur_imgs.clear();
        for (auto & k : req) if ((size_t) k.at < L) S.cur_imgs.push_back(k);
        out.n_reused = (int) L;
        out.enc_hits = r.enc_hits;
        for (auto & im : r.imgs) {
            out.img_rows += im.nx;
            out.img_rows_reused += std::max(0, std::min((int) L, im.at + im.nx) - im.at);
        }
        std::vector<const float *> rows;   // forward_rows: a chunk's image rows (null: a text token)
        auto feed = [&](int a, int e) {
            while (a < e) {
                const int n = std::min(m.n_ubatch(), e - a);
                bool img = false;
                if (!r.imgs.empty()) {
                    rows.assign(n, nullptr);
                    for (auto & im : r.imgs)
                        for (int t = std::max(a, im.at); t < std::min(a + n, im.at + im.nx); ++t) {
                            rows[t - a] = im.embd->data() + (size_t) (t - im.at) * mc_.ink.n_embd;
                            img = true;
                        }
                }
                if (img) m.forward_rows(&T[a], rows.data(), n);
                else m.forward(&T[a], n, false);
                S.cur.insert(S.cur.end(), T.begin() + a, T.begin() + a + n);
                a += n;
                if (a < N && ink_gone() && j.gone()) throw ReadGone();   // the other slots wait while this one reads
            }
        };
        auto ck_save = [&](const std::vector<int32_t> & p) { S.ck->save(p, m.stream(), img_ident(req, p.size())); };
        int z = 0;   // a checkpoint where the last image span ends (InkEngine's)
        for (auto & im : r.imgs) z = std::max(z, im.at + im.nx);
        if (edit_checkpoint) {
            // For images keep the existing fixed cut at the last image end. An extra text cut
            // could evict that snapshot on a slot with room for only two checkpoints.
            S.ck->prefill(T, (int) L, m.stream(), feed, [] {},
                          [&](size_t n) { return img_ident(req, n); }, z, z == 0);
        } else if ((int) L < N - 1) {
            int a = (int) L;
            if (a < z && z < N - 1) { feed(a, z); ck_save(std::vector<int32_t>(T.begin(), T.begin() + z)); a = z; }
            feed(a, N - 1);
            ck_save(std::vector<int32_t>(T.begin(), T.end() - 1));
        }
        S.cur_imgs = req;
        feed(std::max((int) L, N - 1), N);
        S.smp = std::make_unique<Sampler>(r.sp, m.n_vocab());
        if (r.grammar) S.smp->set_tool_grammar(*tx, *r.grammar);
        static const bool topk_env = !getenv("G9_INK_TOPK") || atoi(getenv("G9_INK_TOPK")) != 0;
        S.tkK = topk_env && !r.grammar && r.logprobs < 0 && r.ink_call < 0 ? S.smp->topk_needed() : 0;
        std::vector<float> lg(m.n_vocab());
        int32_t ki[64]; float kv[64];
        if (S.tkK > 0) m.topk_to_host(S.tkK, ki, kv);
        S.t1 = clk::now();
        out.t_prompt = std::chrono::duration<double>(S.t1 - t0).count();
        // row 0 of the last forward: logits_to_host(out, 0) reads it (the forward's one row)
        if (S.tkK > 0) S.y = S.smp->sample_topk(ki, kv, S.tkK), S.y = fix_first(S, S.y, lg);
        else S.y = pick(S, 0, nullptr, nullptr, lg);
        emit(S, S.y, lg);
    }
    // the first token's rules after a top-K draw (as pick)
    int32_t fix_first(Slot & S, int32_t y, std::vector<float> & lg) {
        const GenReq & r = S.job->r;
        if (r.ink_call >= 0 && (y == r.ink_text || (y == r.ink_think && S.thought))) y = r.ink_call;
        if (y == r.ink_think) S.thought = true;
        if (!S.smp->allowed(y)) {
            m_->logits_to_host(lg.data(), 0);
            y = S.smp->sample_allowed(lg.data(), y);
        }
        S.smp->accept(y);
        return y;
    }

    // one decode step of the active slots: decode_batch (chunks of up to 8), one top-K over the rows, then each picks
    void step(const std::vector<int> & act) {
        Inkling & m = *m_;
        std::vector<float> lg(m.n_vocab());
        for (size_t c0 = 0; c0 < act.size(); c0 += 8) {
            const int B = (int) std::min(act.size() - c0, (size_t) 8);
            std::vector<int> sl(act.begin() + c0, act.begin() + c0 + B), tk(B);
            for (int b = 0; b < B; ++b) tk[b] = S_[sl[b]].y;
            m.decode_batch(sl.data(), tk.data(), B);
            int K = 1;
            for (int b = 0; b < B; ++b) K = std::max(K, S_[sl[b]].tkK);
            std::vector<int32_t> ki((size_t) B * K); std::vector<float> kv((size_t) B * K);
            m.topk_rows(B, K, ki.data(), kv.data());
            for (int b = 0; b < B; ++b) {
                Slot & S = S_[sl[b]];
                S.cur.push_back(S.y);
                // the device top-K is sorted: the sampler's top tkK are the row's first tkK
                const int32_t y = pick(S, b, &ki[(size_t) b * K], &kv[(size_t) b * K], lg);
                S.y = y;
                if (emit(S, y, lg) && (int) S.cur.size() + 1 >= n_ctx_) { S.job->out.finish = "length"; S.done = true; }
            }
        }
    }

    void loop() {
        for (;;) {
            std::vector<int> started;
            std::vector<size_t> reuse;   // a started slot's prefix shared with its prompt (for the gauges)
            {
                std::unique_lock<std::mutex> lk(qm_);
                auto busy = [&] { for (auto & S : S_) if (S.job) return true; return false; };
                qcv_.wait(lk, [&] { return stop_ || !q_.empty() || busy(); });
                if (stop_) return;
                while (!q_.empty()) {
                    int best = -1; size_t bl = 0;
                    for (int s = 0; s < (int) S_.size(); ++s) {
                        if (S_[s].job) continue;
                        size_t L = 0;
                        const auto & c = S_[s].cur; const auto & T = q_.front()->T;
                        while (L < c.size() && L < T.size() && c[L] == T[L]) ++L;
                        if (best < 0 || L > bl || (L == bl && S_[s].used < S_[best].used)) { best = s; bl = L; }
                    }
                    if (best < 0) break;
                    S_[best].job = q_.front(); q_.pop_front();
                    started.push_back(best); reuse.push_back(bl);
                }
            }
            for (size_t i = 0; i < started.size(); ++i) {
                const int s = started[i];
                g_pf.begin(s, (int) (S_[s].job->T.size() - reuse[i]), (int) reuse[i]);
                try { start(s); }
                catch (const ReadGone &) {   // G9_INK_GONE: the client left while its prompt was read
                    Slot & S = S_[s];
                    Job & j = *S.job;
                    j.cancel = true; j.out.finish = "cancelled"; S.done = true; S.t1 = clk::now();
                    m_->use_slot(s);
                    if (j.r.imgs.empty() && m_->n_past() == (int) S.cur.size() && S.cur.size() > (size_t) j.out.n_reused) {
                        S.ck->save(S.cur, m_->stream());   // a retry, or another request in between, goes on from here
                        G9_CK(hipStreamSynchronize(m_->stream()));
                        fprintf(stderr, "g9-server: slot %d: the client left while its prompt was read: the %zu tokens read so far are kept\n", s, S.cur.size());
                    } else { S.cur.clear(); S.cur_imgs.clear(); m_->reset(); }
                }
                catch (const std::exception & e) {
                    S_[s].job->err = e.what(); S_[s].done = true; S_[s].cur.clear();
                    m_->use_slot(s); m_->reset();
                }
                g_pf.end(s);
            }
            std::vector<int> act;
            for (int s = 0; s < (int) S_.size(); ++s) {
                if (S_[s].job && S_[s].done) finish(s);
                else if (S_[s].job) act.push_back(s);
            }
            if (act.empty()) continue;
            try { step(act); }
            catch (const std::exception & e) {
                for (int s : act) { S_[s].job->err = e.what(); S_[s].done = true; S_[s].cur.clear(); m_->use_slot(s); m_->reset(); }
            }
            for (int s : act) if (S_[s].job && S_[s].done) finish(s);
        }
    }

    GGUFFile f_;
    ModelConfig mc_;
    std::unique_ptr<Inkling> m_;
    std::vector<Slot> S_;
    int n_ctx_;
    int dev_ = 0;   // the card (G9_INK_CARDS, ink_card)
    uint64_t tick_ = 0;
    std::mutex qm_;
    std::condition_variable qcv_;
    std::deque<std::shared_ptr<Job>> q_;
    bool stop_ = false;
    std::thread th_;
};

#include "g9-server-solo.inc"      // Cascade-3 30B-A3B: SoloEngine (verify_n + NgramStack/G9_REPO_INDEX + grammar jump/filter)
#include "g9-server-glimmer.inc"   // Muse Glimmer 1.5: GlimmerEngine (DFlash-2 + lookup drafts), GlimmerSlots (--slots N), GlimmerImages (--mmproj)

static GenOut gen_counted(GenEngine & eng, const std::vector<int32_t> & T, const GenReq & r,
                          const std::function<bool(const std::string &, bool)> & on_text) {
    struct In { In() { g9guard::beat(); ++g_met.inflight; } ~In() { --g_met.inflight; } } in;
    const g9guard::Running run(r.gone);
    try {
        GenOut o = eng.generate(T, r, [&](const std::string & t, bool fin) { g9guard::beat(); return on_text(t, fin); });
        if (g9guard::ended && o.finish == "cancelled") throw std::runtime_error("ended");
        std::lock_guard<std::mutex> lk(g_met.mu);
        ++g_met.req_ok; g_met.n_prompt += o.n_prompt - o.n_reused; g_met.n_reused += o.n_reused; g_met.n_gen += o.n_gen;
        g_met.t_prompt += o.t_prompt; g_met.t_gen += o.t_gen;
        return o;
    } catch (...) {
        { std::lock_guard<std::mutex> lk(g_met.mu); ++g_met.req_err; }
        if (!g9guard::ended) throw;
        if (r.gone) r.gone->store(false);   // the server ended it, the client is still there: it gets the error
        throw std::runtime_error("the server is stopping; the reply is not complete");
    }
}

static std::string rand_id(const char * pre) {
    static std::atomic<uint64_t> n{0};
    char b[64]; snprintf(b, sizeof b, "%s%llx%llx", pre, (unsigned long long) time(nullptr), (unsigned long long) ++n);
    return b;
}

#include "server_diag.inc"   // GET /v1/diag: bug-report facts, the log tail, throttle visibility
// A request ready for the engine, whatever API it came in by: prompt tokens, sampler, grammar, and the parser that
// splits the reply text into reasoning, content and tool calls.
struct Prep {
    std::shared_ptr<common_chat_params> cp = std::make_shared<common_chat_params>();
    std::vector<int32_t> toks;
    GenReq g;
    bool stream = false;
    std::function<common_chat_msg(const std::string &, bool)> parse;
    std::function<size_t(const std::string &)> consumed;   // Inkling: see StreamGuard::consumed_end
};
struct Reply {
    common_chat_msg msg;
    GenOut o;
};
// not streamed: the whole reply, parsed with the same rescue as streaming; a half-read call is given as the text it
// was, not as a call
// G9_WHOLE_PROBE (default 1): a request answered in one piece (no stream) stops when its client leaves. Its socket is looked
// at once a second (as a stream's KeepAlive does) and the request ends as cancelled. 2.1.2 never set `gone` for these: a
// client that timed out left its request reading and writing to the end, holding a slot, while its retry queued behind
// it. 0: run to the end (2.1.2).
static bool whole_probe() { static const bool on = !getenv("G9_WHOLE_PROBE") || atoi(getenv("G9_WHOLE_PROBE")) != 0; return on; }
static Reply run_whole(GenEngine & eng, const Prep & p, const httplib::Request * rq = nullptr) {
    Reply r;
    std::unique_ptr<KeepAlive> watch;
    if (rq && p.g.gone && whole_probe())
        watch = std::make_unique<KeepAlive>([](const char *, size_t) { return true; }, std::chrono::milliseconds(0), "", p.g.gone,
                                            [rq] { return !rq->is_connection_closed(); });
    r.o = gen_counted(eng, p.toks, p.g, [](const std::string &, bool) { return true; });
    watch.reset();
    StreamGuard guard;
    guard.consumed_end = p.consumed;
    guard.step(r.o.text, true, p.parse);
    r.msg = guard.prev;
    r.msg.role = "assistant";
    if ((r.o.finish == "stop" && guard.unfinished_call()) || cut_in_call(guard, r.o.finish)) { r.msg.tool_calls.clear(); r.msg.content = text_after_thinking(r.o.text, r.msg); }
    return r;
}
// streamed: each delta to on_diff (false: the client is gone, the request is cancelled); guard holds what was sent
static GenOut run_streamed(GenEngine & eng, const Prep & p, StreamGuard & guard, const std::function<bool(const common_chat_msg_diff &)> & on_diff) {
    guard.consumed_end = p.consumed;
    return gen_counted(eng, p.toks, p.g, [&](const std::string & text, bool final) {
        for (auto & d : guard.step(text, final, p.parse)) if (!on_diff(d)) return false;
        return true;
    });
}
// the reply message as OpenAI JSON, every tool call with an id
static std::string utf8_clean(const std::string & s) {   // invalid UTF-8 bytes as U+FFFD (a model can write any bytes)
    return json::parse(json(s).dump(-1, ' ', false, json::error_handler_t::replace)).get<std::string>();
}
static json oai_message(const common_chat_msg & msg0) {
    common_chat_msg msg = msg0;
    msg.content = utf8_clean(msg.content);
    msg.reasoning_content = utf8_clean(msg.reasoning_content);
    for (auto & tc : msg.tool_calls) { tc.name = utf8_clean(tc.name); tc.arguments = utf8_clean(tc.arguments); }
    json mj = json::parse(msg.to_json_oaicompat().dump());
    mj["role"] = "assistant";
    if (mj.contains("tool_calls")) for (auto & tc : mj["tool_calls"]) if (!tc.contains("id") || tc["id"].get<std::string>().empty()) tc["id"] = rand_id("call_");
    return mj;
}
static int64_t file_size(const std::string & p) {
    FILE * f = fopen(p.c_str(), "rb");
    if (!f) return 0;
    fseeko(f, 0, SEEK_END);
    const int64_t n = (int64_t) ftello(f);
    fclose(f);
    return n;
}

// Inkling's card. G9_INK_CARDS (default 1): --cards N (or G9_CARDS=N) puts Inkling on card N; with several cards it runs
// on the first, with a note (one Inkling a server); a layer, tensor or row split is not Inkling's, also noted. 0: 2.1.2's
// way (card 0, the options ignored without a word).
static int ink_card(const std::string & cards_arg) {
    const char * e = getenv("G9_INK_CARDS");
    if (e && atoi(e) == 0) return 0;
    for (const char * v : {"G9_SPLIT", "G9_TSPLIT", "G9_RSPLIT"})
        if (const char * x = getenv(v); x && *x) fprintf(stderr, "g9-server: Inkling runs on one card: %s=%s is not used\n", v, x);
    if (cards_arg.empty()) return 0;
    int nd = 0;
    G9_CK(hipGetDeviceCount(&nd));
    const std::vector<int> c = Replicas{parse_replica_groups(cards_arg.c_str(), nd)}.all();
    if (c.size() > 1) fprintf(stderr, "g9-server: Inkling runs on one card: --cards %s, card %d used (--slots for several chats)\n", cards_arg.c_str(), c[0]);
    return c[0];
}

// --chat-template TEXT|FILE|chatml, --chat-template-file FILE, --chat-template-kwargs JSON, else G9_CHAT_TEMPLATE_FILE, G9_CHAT_TEMPLATE,
// G9_CHAT_TEMPLATE_KWARGS (a file wins over a text of the same kind, a flag over every variable). Called before the first Text is
// made; throws when a file cannot be read or the kwargs are not what they should be, so that nothing is loaded first.
struct TemplateFlags {
    std::optional<std::string> text, file, kwargs;
    void apply() const {
        const auto env = [](const char * k) { const char * v = getenv(k); return std::string(v ? v : ""); };
        if (file) set_chat_template_override(*file, true);
        else if (text) set_chat_template_override(*text);
        else if (const std::string f = env("G9_CHAT_TEMPLATE_FILE"); !f.empty()) set_chat_template_override(f, true);
        else if (const std::string t = env("G9_CHAT_TEMPLATE"); !t.empty()) set_chat_template_override(t);
        set_default_template_kwargs(kwargs ? *kwargs : env("G9_CHAT_TEMPLATE_KWARGS"));
    }
};

int clef_main(int argc, char ** argv);
extern char ** environ;
static std::string base_prompt_key(const std::string & model, const std::string & drafter, const std::string & mtp, bool kv_q8) {
    std::string k = std::string("kv ") + (kv_q8 ? "q8_0" : "f16");
    std::vector<std::string> files{model, drafter, mtp, "/proc/self/exe"};
    if (const size_t at = model.rfind("-00001-of-"); at != std::string::npos)   // a model in several files: the others too
        for (int i = 2, n = std::min(999, atoi(model.c_str() + at + 10)); i <= n; ++i) files.push_back(std::string(model).replace(at + 1, 5, std::to_string(100000 + i).substr(1)));
    for (const std::string & f : files) {
        struct stat st{};
        if (f.empty() || ::stat(f.c_str(), &st) != 0) continue;
        k += "\n" + std::to_string((long long) st.st_size) + " " + std::to_string((long long) st.st_mtim.tv_sec) + "." + std::to_string((long) st.st_mtim.tv_nsec) + " " + std::to_string((unsigned long long) st.st_ino);
    }
    std::vector<std::string> env;
    for (char ** e = environ; *e; ++e) if (!strncmp(*e, "G9_", 3) && strncmp(*e, "G9_BASE_", 8)) env.push_back(*e);
    std::sort(env.begin(), env.end());
    for (auto & e : env) k += "\n" + e;
    return k;
}
int main(int argc, char ** argv) {
    if (argc>1 && std::string(argv[1])=="--clef") return clef_main(argc,argv);
    std::string cards_arg = getenv("G9_CARDS") ? getenv("G9_CARDS") : "";   // --cards A,B
    g9diag::log_init();   // stderr unchanged; its last 200 lines kept for /v1/diag
    if (const char * e = getenv("G9_EDIT_CHECKPOINT")) edit_checkpoint = atoi(e) != 0;   // --edit-checkpoint also turns it on
    if (const char * e = getenv("G9_SYS_CHECKPOINT")) sys_checkpoint = atoi(e) != 0;     // --sys-checkpoint also turns it on
    if (const char * e = getenv("G9_CHAT_RESUME_MB")) chat_resume_mb = (size_t) std::max(0, atoi(e));   // --chat-resume MB
    if (const char * e = getenv("G9_CHAT_RESUME_MIN")) chat_resume_min = std::max(1, atoi(e));
    auto env_n = [](const char * k, auto & v) { if (const char * e = getenv(k)) v = std::max(0, atoi(e)); };
    env_n("G9_BASE_CACHE_MB", base_mb); env_n("G9_BASE_CARD_MB", base_card_mb); env_n("G9_BASE_DISK_MB", base_disk_mb);
    env_n("G9_BASE_CARD_IDLE", base_card_idle); env_n("G9_BASE_RAM_IDLE", base_ram_idle); env_n("G9_BASE_MIN", base_min);
    if (const char * e = getenv("G9_BASE_DIR")) base_dir = e;
    if (argc >= 2 && argv[1][0] == '-' && argv[1][1] == '-') return g9rag::rag_main(argc, argv);   // no chat model: --embed / --rerank only
    if (argc < 2) {
        fprintf(stderr, "usage: g9-server MODEL.gguf [--host H] [--port P] [--ctx N] [--mtp D|auto] [--mtp-file F|none] [--alias NAME] [--no-think]\n"
                        "                 [--kv f16|q8_0|f16-q8_0|rotor4] [--api-key KEY | --api-key-file F] [--slots N] [--batch-max B] [--mmproj F]\n"
                        "                 [--draft-vocab N] [--mtp-gap G] [--edit-checkpoint] [--sys-checkpoint] [--chat-resume MB]\n"
                        "                 [--dflash-file F] [--dflash-n-max N]   (Muse Glimmer: DFlash-2 drafts)\n"
                        "                 [--cards A,B | 'A,B;C,D']   (replicas: a model a card, or a model split over each group)\n"
                        "                 [--video-fps F] [--video-max-frames N] [--video-dir D]\n"
                        "                 [--embed EMB.gguf] [--rerank RERANK.gguf] [--embed-ctx N]\n"
                        "                 [--temp T] [--top-p P] [--top-k K] [--min-p P] [--presence-penalty P]\n"
                        "                 [--frequency-penalty P] [--repeat-penalty P] [--repeat-last-n N]   (request defaults)\n"
                        "                 [--chat-template TEXT|FILE|chatml | --chat-template-file F] [--chat-template-kwargs JSON]\n"
                        "       g9-server --embed EMB.gguf [--rerank RERANK.gguf] [--host H] [--port P] ...   (embeddings / reranking only)\n");
        return 1;
    }
    if (const char * e = getenv("G9_DFLASH")) dflash_path = e;
    FitNemoOpts nemo;   // NemoChonk: KV type, drafts, MTP block
    std::string host = "127.0.0.1", alias, kv_arg, mtp_file, api_key, mmproj, video_dir;
    VideoOpts video_def;
    int port = 8080, n_ctx = 32768, mtp_d = -1, n_slots = 1, bmax = 4;   // mtp_d -1: not given (the head file's depth, else off); -2: auto
    int vocab_arg = -1, dfl_n_max = -1;
    float gap_arg = -1;
    bool think_default = true, kv_q8 = false, ctx_given = false, bmax_given = false;
    SamplerParams sp_def;   // --temp ... --repeat-last-n: what a request gets for the fields it leaves out
    TemplateFlags tmpl;
    g9rag::Rag rag;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() {
            if (i + 1 >= argc) { fprintf(stderr, "g9-server: %s needs a value\n", a.c_str()); exit(1); }
            return std::string(argv[++i]);
        };
        if (a == "--host") host = next();
        else if (a == "--api-key") api_key = next();
        else if (a == "--api-key-file") {   // keeps the key out of the process list
            const std::string p = next();
            FILE * f = fopen(p.c_str(), "rb");
            if (!f) { fprintf(stderr, "g9-server: cannot read %s\n", p.c_str()); return 1; }
            char buf[512]; const size_t n = fread(buf, 1, sizeof buf, f); fclose(f);
            api_key.assign(buf, n);
            while (!api_key.empty() && isspace((unsigned char) api_key.back())) api_key.pop_back();
            if (api_key.empty()) { fprintf(stderr, "g9-server: %s is empty\n", p.c_str()); return 1; }
        }
        else if (a == "--port") port = std::stoi(next());
        else if (a == "--ctx") { n_ctx = std::stoi(next()); ctx_given = true; }
        else if (a == "--mtp") { const std::string v = next(); mtp_d = v == "auto" ? -2 : std::stoi(v); }
        else if (a == "--mtp-gap") gap_arg = std::stof(next());
        else if (a == "--mtp-file") mtp_file = next();
        else if (a == "--dflash") dflash_path = next();
        else if (a == "--dflash-file") dflash_path = next();   // Muse Glimmer: the DFlash-2 drafter (Qwen4: as --dflash)
        else if (a == "--dflash-n-max") dfl_n_max = std::stoi(next());   // Muse Glimmer: drafts a DFlash-2 cycle at most (1 .. 15)
        else if (a == "--draft-vocab") vocab_arg = std::max(0, std::stoi(next()));
        else if (a == "--edit-checkpoint") edit_checkpoint = true;
        else if (a == "--sys-checkpoint") sys_checkpoint = true;
        else if (a == "--chat-resume") chat_resume_mb = (size_t) std::max(0, std::stoi(next()));
        else if (a == "--base-cache") base_mb = (size_t) std::max(0, std::stoi(next()));
        else if (a == "--base-card") base_card_mb = (size_t) std::max(0, std::stoi(next()));
        else if (a == "--base-disk") base_disk_mb = (size_t) std::max(0, std::stoi(next()));
        else if (a == "--base-dir") base_dir = next();
        else if (a == "--base-card-idle") base_card_idle = std::max(0, std::stoi(next()));
        else if (a == "--base-ram-idle") base_ram_idle = std::max(0, std::stoi(next()));
        else if (a == "--no-warmup") setenv("G9_WARMUP", "0", 1);   // no load-time warm-up (Engine / InkEngine warmup)
        else if (a == "--chat-template") tmpl.text = next();
        else if (a == "--chat-template-file") tmpl.file = next();
        else if (a == "--chat-template-kwargs") tmpl.kwargs = next();
        else if (a == "--alias") alias = next();
        else if (a == "--no-think") think_default = false;
        else if (a == "--temp") sp_def.temp = std::stof(next());
        else if (a == "--top-p") sp_def.top_p = std::stof(next());
        else if (a == "--top-k") sp_def.top_k = std::stoi(next());
        else if (a == "--min-p") sp_def.min_p = std::stof(next());
        else if (a == "--presence-penalty") sp_def.pres_pen = std::stof(next());
        else if (a == "--frequency-penalty") sp_def.freq_pen = std::stof(next());
        else if (a == "--repeat-penalty") sp_def.rep_pen = std::stof(next());
        else if (a == "--repeat-last-n") sp_def.pen_last_n = std::stoi(next());
        else if (a == "--kv") { kv_arg = next(); kv_q8 = kv_arg == "q8_0"; }   // f16-q8_0: Muse Glimmer; rotor4: NemoChonk & Muse Glimmer
        else if (a == "--slots") n_slots = std::max(1, std::stoi(next()));
        else if (a == "--batch-max") { bmax = std::max(1, std::stoi(next())); bmax_given = true; }
        else if (a == "--mmproj") {
            mmproj = next();
            struct stat sb;
            if (stat(mmproj.c_str(), &sb) == 0) vision_vram = (size_t) sb.st_size + ((size_t) 1 << 30);   // and its work buffers
        }
        else if (a == "--cards") cards_arg = next();
        else if (a == "--video-fps") video_def.fps = std::stof(next());
        else if (a == "--video-max-frames") video_def.max_frames = std::max(1, std::stoi(next()));
        else if (a == "--video-dir") video_dir = next();
        else if (rag.arg(a, next)) {}
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }
    if (alias.empty()) { alias = argv[1]; alias = alias.substr(alias.find_last_of('/') + 1); }
    try { tmpl.apply(); } catch (const std::exception & e) { fprintf(stderr, "g9-server: %s\n", e.what()); return 1; }
    // embedding / reranker models first: the chat model's fit check then sees the VRAM they hold
    try { rag.load(); } catch (const std::exception & e) { fprintf(stderr, "g9-server: %s\n", e.what()); return 1; }
    bool small_schema_room = false, tool_checkpoint = false;
    bool vision_prefix = false;
    static_assert(std::atomic<bool>::is_always_lock_free);
    static std::atomic<bool> stopping{false};
    bool staged_nemo = false;
    bool cascade = false;
    Arch arch = Arch::QWEN35;
    KvQuantType gl_kv = KvQuantType::F16;
    Replicas rep;                         // --cards
    std::unique_ptr<SplitEnv> split_env;   // groups of several cards: until the engines (and the vision tower) are made
    int per = 1;                          // slots a replica
    int ink_dev = 0;                      // Inkling's card (ink_card)
    try {   // check the model fits before loading it; the default context shrinks to what fits
        vram_limit_from_env();
        GGUFFile ff;
        ff.open(argv[1]);
        const ModelConfig mc = load_config(ff);
        arch = mc.arch;
        cascade = Cascade::matches(mc);
        tool_checkpoint = arch == Arch::QWEN35 && !mc.qwen.moe && !mc.qwen.qwen4 &&
                          getenv("G9_TOOL_CHECKPOINT") && std::string(getenv("G9_TOOL_CHECKPOINT")) == "1";
        small_schema_room = arch == Arch::QWEN35 && !mc.qwen.moe && mc.qwen.n_embd == 2560 && mc.qwen.n_layer == 32;
        // A later image cannot retroactively checkpoint the first text turn. Require an explicit projector.
        vision_prefix = !mmproj.empty() && !sys_checkpoint && !getenv("G9_SYS_CHECKPOINT") && !edit_checkpoint &&
                        n_slots == 1 && dflash_path.empty() && arch == Arch::QWEN35 && !mc.qwen.moe && !mc.qwen.qwen4 &&
                        mc.qwen.n_layer == 32 && (mc.qwen.n_embd == 2560 || mc.qwen.n_embd == 4096);
        if (arch != Arch::QWEN35 && arch != Arch::INKLING && arch != Arch::GLIMMER && arch != Arch::FLINT && arch != Arch::NEMOCHONK && arch != Arch::GEMMA4 && !cascade) throw std::runtime_error("unsupported architecture");
        if (base_mb > 0 && arch == Arch::GLIMMER && gl_env_kv_paged()) {
            sys_checkpoint = true;
            fprintf(stderr, "g9-server: --base-cache + G9_GL_KV_PAGED=1: enabling 64-aligned system-prompt checkpoints for CoW paged KV reuse\n");
            base_mb = 0;
        } else if (base_mb > 0 && arch != Arch::QWEN35) {
            fprintf(stderr, "g9-server: --base-cache: Qwen single-card models only (or Muse Glimmer with G9_GL_KV_PAGED=1), not used\n");
            base_mb = 0;
        }
        if (base_mb > 0) { sys_checkpoint = true; base_key = base_prompt_key(argv[1], dflash_path, mtp_file, kv_q8); }
        if (kv_arg == "rotor4" && arch != Arch::NEMOCHONK && arch != Arch::GLIMMER && arch != Arch::GEMMA4 && arch != Arch::QWEN35 && !cascade)
            fprintf(stderr, "g9-server: --kv rotor4 is NemoChonk / Muse Glimmer / Qwen / Gemma 4 / Cascade-3 only: ignored\n");
        if (kv_arg == "f16-q8_0" && arch != Arch::GLIMMER) fprintf(stderr, "g9-server: --kv f16-q8_0 is Muse Glimmer only: ignored\n");
        // --cards: Qwen takes a list of single cards; every model that can be split takes groups of several ('0,1;2,3')
        if (!cards_arg.empty() && (arch == Arch::QWEN35 || ((arch == Arch::GLIMMER || arch == Arch::NEMOCHONK) && cards_arg.find(';') != std::string::npos))) {
            int nd = 0;
            G9_CK(hipGetDeviceCount(&nd));
            rep.groups = parse_replica_groups(cards_arg.c_str(), nd);
            const auto by_size = [](const std::vector<int> & a, const std::vector<int> & b) { return a.size() < b.size(); };
            const std::vector<int> & big = *std::max_element(rep.groups.begin(), rep.groups.end(), by_size);
            const size_t most = big.size(), least = std::min_element(rep.groups.begin(), rep.groups.end(), by_size)->size();
            const char * user = SplitEnv::set();
            if (most > 1) {
                if (arch == Arch::GLIMMER && least < 2)
                    throw std::runtime_error("--cards " + cards_arg + ": Muse Glimmer: every replica needs two cards or more");
                const bool row = arch == Arch::NEMOCHONK || mc.qwen.qwen4;
                rep.var = row ? "G9_RSPLIT" : "G9_TSPLIT";
                rep.kind = arch == Arch::QWEN35 && row ? "row split" : "tensor split";
                if (user) fprintf(stderr, "g9-server: --cards %s names the cards of each replica: %s=%s is not used\n", cards_arg.c_str(), user, getenv(user));
                split_env = std::make_unique<SplitEnv>();
                split_env->use(rep.var, big);   // the MTP head is picked for all replicas below: one that a split takes
            } else if (arch != Arch::QWEN35) rep.groups.clear();   // '0;1' is 0,1: see the notes below
            else if (rep.groups.size() > 1 && user)
                throw std::runtime_error("--cards " + cards_arg + " puts the whole model on each card: not with " + user + "=" + getenv(user) +
                                         " (a model split over each group of cards: --cards '0,1;2,3')");
        }
        const int n_rep = std::max(1, (int) rep.groups.size());
        const auto share_slots = [&] { per = (n_slots + n_rep - 1) / n_rep; };
        // the context every replica has room for: fit(i) sizes replica i (the first one last) and lowers n_ctx
        const auto fit_replicas = [&](const std::function<void(size_t)> & fit) {
            for (int i = n_rep; i-- > 0;) {
                if (rep.multi()) {
                    fprintf(stderr, "fit: replica %d, card%s %s:\n", i, rep.groups[i].size() > 1 ? "s" : "", card_list(rep.groups[i]).c_str());
                    split_env->use(rep.var_of(i, arch), rep.groups[i]);
                }
                if (rep.groups.size() > 1 || (rep.groups.size() == 1 && rep.groups[0][0])) G9_CK(hipSetDevice(rep.groups[i][0]));
                fit(i);
            }
        };
        if (arch == Arch::GLIMMER) {
            const int most = Glimmer::MAX_SLOTS * n_rep;
            if (n_slots > most) { fprintf(stderr, "g9-server: Muse Glimmer: --slots %d at most\n", most); n_slots = most; }
            share_slots();
            if (!cards_arg.empty() && !rep.multi())
                fprintf(stderr, "g9-server: Muse Glimmer: --cards %s is not used (G9_TSPLIT=a,b splits it over two cards, --cards 'a,b;c,d' runs a split model on each pair)\n", cards_arg.c_str());
            // the drafter: --dflash-file / --dflash / G9_DFLASH, else an --mtp-file whose general.architecture is dflash
            if (dflash_path.empty() && !mtp_file.empty() && mtp_file != "none") {
                GGUFFile df;
                df.open(mtp_file);
                if (df.arch() == "dflash") dflash_path = mtp_file;
                else fprintf(stderr, "g9-server: Muse Glimmer has no MTP head: --mtp-file %s (architecture %s) is not used\n", mtp_file.c_str(), df.arch().c_str());
            }
            if (mtp_d == 0 && !dflash_path.empty()) { fprintf(stderr, "g9-server: --mtp 0: DFlash-2 off\n"); dflash_path.clear(); }
            if (dfl_n_max < 0) dfl_n_max = mtp_d > 0 ? std::min(mtp_d, 15) : 15;   // --mtp N (or auto: 15)
            dfl_n_max = std::max(1, std::min(15, dfl_n_max));
            struct stat sd;
            if (!dflash_path.empty()) {
                if (stat(dflash_path.c_str(), &sd) != 0) throw std::runtime_error("cannot read the DFlash-2 drafter " + dflash_path);
                fit_extra = (size_t) sd.st_size + DFlash2Drafter::scratch_bytes(mc.glim.n_vocab) + per * DFlash2Ctx::bytes() + ((size_t) 64 << 20);   // a context a slot
            }
            gl_kv = fit_glimmer_kv(kv_arg);
            const int chunk = getenv("G9_PCHUNK") ? std::max(Glimmer::NMAX + 1, atoi(getenv("G9_PCHUNK"))) : GlimmerOptions().prefill_chunk;
            const auto fit = [&] { return fit_glimmer_ctx(ff, mc.glim, chunk, dflash_path.empty() ? 0 : dfl2::NTAP, n_ctx, ctx_given, per, argv[1], (int) gl_kv); };
            // --mmproj: room for the vision tower on the (first replica's) home card, which is made after the engine (GlimmerImages). It encodes on
            // the CPU when the card has none, so where a --ctx (or the model) fits only without that room, it goes without
            const char * ts = getenv("G9_TSPLIT");
            const size_t vis_room = !mmproj.empty() && GlimmerImages::want_gpu(ts && *ts ? atoi(ts) : 0) && GlimmerImages::is_glimmer(mmproj)
                                  ? glimmer_vision_gpu_need_bytes(mmproj, glimmer_image_max_tokens()) : 0;
            fit_replicas([&](size_t i) {
                if (i > 0) { n_ctx = fit(); return; }
                fit_extra += vis_room;
                try {
                    n_ctx = fit();
                    if (vis_room) fprintf(stderr, "fit: %.1f GB of that kept for the vision tower on the home card (G9_VISION_GPU=0: images on the CPU)\n", vis_room / 1e9);
                } catch (const std::exception &) {
                    if (!vis_room) throw;
                    fit_extra -= vis_room;
                    n_ctx = fit();   // throws when it does not fit either way
                    fprintf(stderr, "g9-server: Muse Glimmer: no room for the vision tower (%.1f GB) beside --ctx %d: images will be encoded on the CPU, slowly. "
                                    "A smaller --ctx puts it on the card\n", vis_room / 1e9, n_ctx);
                }
            });
            mtp_d = dflash_path.empty() ? 0 : dfl_n_max;   // the log line's "mtp": DFlash-2 drafts a cycle
        }
        if (cascade) {
            ink_dev = ink_card(cards_arg);
            if (ink_dev) G9_CK(hipSetDevice(ink_dev));
            if (n_slots > 1) fprintf(stderr, "g9-server: Cascade-3: one slot\n");
            n_slots = 1;
            if (!mmproj.empty()) throw std::runtime_error("Cascade-3 takes text only: not with --mmproj");
            if (mtp_d > 0 || (!mtp_file.empty() && mtp_file != "none")) fprintf(stderr, "g9-server: Cascade-3: no MTP head: --mtp off\n");
            mtp_d = 0; mtp_file.clear();
            if (!kv_arg.empty() && (kv_arg == "f16" || kv_arg == "q8_0" || kv_arg == "rotor4"))
                setenv("G9_KV", kv_arg.c_str(), 0);
            n_ctx = fit_ctx(Cascade::fit(ff, mc), std::min(n_ctx, mc.qwen.n_ctx_train), ctx_given, 1, argv[1]);
        }
        if (arch == Arch::GEMMA4) {
            ink_dev = ink_card(cards_arg);
            if (ink_dev) G9_CK(hipSetDevice(ink_dev));
            if (n_slots > 1) fprintf(stderr, "g9-server: Gemma 4: one slot\n");
            n_slots = 1;
            if (kv_q8) fprintf(stderr, "g9-server: Gemma 4: f16 KV cache only (--kv q8_0 ignored)\n");
            kv_q8 = false;
            mtp_file = mtp_d == 0 ? "" : Gemma4::find_draft(argv[1], mc.gemma, mtp_file);
            if (mtp_d > 0 && mtp_file.empty()) fprintf(stderr, "g9-server: Gemma 4: no MTP head beside the model (--mtp-file PATH): --mtp off\n");
            mtp_d = mtp_file.empty() ? 0 : std::min(mtp_d > 0 ? mtp_d : Gemma4::draft_depth, Gemma4::few - 1);
            mtp_gap = gap_arg >= 0 ? gap_arg : Gemma4::draft_gap;
            GGUFFile head;
            if (mtp_d) { head.open(mtp_file); fprintf(stderr, "g9-server: MTP head %s, up to %d drafts a cycle\n", mtp_file.c_str(), mtp_d); }
            n_ctx = fit_ctx(Gemma4::fit(ff, mc.gemma, true, mtp_d ? &head : nullptr), std::min(n_ctx, mc.gemma.n_ctx_train), ctx_given, 1, argv[1]);
        }
        if (arch == Arch::FLINT) {
            ink_dev = ink_card(cards_arg);
            if (ink_dev) G9_CK(hipSetDevice(ink_dev));
            if (n_slots > 1) fprintf(stderr, "g9-server: Flint: one slot\n");
            n_slots = 1;
            if (mtp_d > 0) fprintf(stderr, "g9-server: no MTP head: --mtp off\n");
            mtp_d = 0;
            if (kv_q8) fprintf(stderr, "g9-server: Flint: f16 KV cache only (--kv q8_0 ignored)\n");
            kv_q8 = false;
            n_ctx = fit_ctx(fit_flint(ff, mc.flint, getenv("G9_FLINT_UB") ? atoi(getenv("G9_FLINT_UB")) : FlintOptions().n_ubatch,
                                      FlintEngine::flint_ckpt_vram(), FlintEngine::flint_swa_keep()), n_ctx, ctx_given, 1, argv[1]);
        }
        if (arch == Arch::NEMOCHONK) {
            const char * stage = getenv("G9_NEMO_HOST_STAGE");
            staged_nemo = stage && atoi(stage);
            // Keep the handler installed through engine destruction, even
            // when a second SIGTERM arrives while the ranks are draining.
            if (staged_nemo && std::signal(SIGTERM, [](int) { stopping.store(true); }) == SIG_ERR)
                throw std::runtime_error("cannot install staged Nemo SIGTERM handler");
            if (n_slots > n_rep) fprintf(stderr, "g9-server: NemoChonk: one slot%s\n", n_rep > 1 ? " a replica" : "");
            n_slots = n_rep;
            if (!cards_arg.empty() && !rep.multi())
                fprintf(stderr, "g9-server: NemoChonk: --cards %s is not used (G9_RSPLIT=a,b[,...] picks its cards, --cards 'a,b;c,d' runs a split model on each pair)\n", cards_arg.c_str());
            nemo.kv = fit_nemo_kv(kv_arg);   // --kv, else G9_KV
            // drafts: on unless --mtp 0. Copies need no MTP block; with one, --mtp auto (the default) is depth 3 or its file's
            if (mtp_d != 0) {
                const MtpHead hd = resolve_nemo_mtp_head(argv[1], mc.nemo, mtp_file);
                MtpSettings ms{};
                fprintf(stderr, "g9-server: %s\n", mtp_settings(hd, !hd.path.empty(), mtp_d < 0 ? -2 : mtp_d, gap_arg, vocab_arg, false, true, ms).c_str());
                if (ms.vocab > 0) fprintf(stderr, "g9-server: NemoChonk: the draft vocab is always the full one\n");
                mtp_d = std::min(ms.depth, NEMO_SPEC_COLS - 1);
                mtp_gap = ms.gap;
                joint_on = gap_arg < 0 && !getenv("G9_MTP_GAP") && DraftStop::joint();   // else the gap, if any
                if (mtp_d > 0) nemo.mtp_path = hd.path;
                const bool hbm_spec = (getenv("G9_NEMO_HBM_DRAFT") && atoi(getenv("G9_NEMO_HBM_DRAFT")) != 0) ||
                                      (getenv("G9_NEMO_HBM_MTP") && atoi(getenv("G9_NEMO_HBM_MTP")) != 0);
                if (mtp_d > 0 || NemoEngine::lookup_on() || hbm_spec) nemo.spec_max = NEMO_SPEC_COLS;
            }
            const bool hbm_mtp_env = getenv("G9_NEMO_HBM_MTP") && atoi(getenv("G9_NEMO_HBM_MTP")) != 0;
            const bool hbm_dr_env = getenv("G9_NEMO_HBM_DRAFT") && atoi(getenv("G9_NEMO_HBM_DRAFT")) != 0;
            fprintf(stderr, "g9-server: NemoChonk: %s KV cache, drafts: %s%s\n", fit_nemo_kv_name(nemo.kv),
                    !nemo.spec_max ? "off" : !mtp_d ? (hbm_dr_env ? "HBM2 self-spec" : "copies only") : NemoEngine::lookup_on() ? "copies, else the MTP block's" : "the MTP block's",
                    hbm_mtp_env ? " (G9_NEMO_HBM_MTP=1 compound HBM2+MTP3)" : hbm_dr_env ? " (G9_NEMO_HBM_DRAFT=1)" : "");
            if (!ctx_given) n_ctx = NemoOptions().n_ctx;
            fit_replicas([&](size_t) { n_ctx = fit_nemo_ctx(ff, mc.nemo, fit_nemo_ubatch(), n_ctx, ctx_given, argv[1], nemo); });
        }
        if (arch == Arch::INKLING) {
            ink_dev = ink_card(cards_arg);
            if (ink_dev) G9_CK(hipSetDevice(ink_dev));   // the fit reads this card's free VRAM
            if (n_slots > 8) { fprintf(stderr, "g9-server: Inkling: --slots 8 at most\n"); n_slots = 8; }
            if (mtp_d > 0) fprintf(stderr, "g9-server: no MTP head: --mtp off\n");
            mtp_d = 0;
            n_ctx = fit_ctx(fit_ink(ff, mc.ink, getenv("G9_INK_UB") ? atoi(getenv("G9_INK_UB")) : InkOptions().n_ubatch,
                                    ckpt_vram_per_slot(n_slots), kv_q8),   // as InkEngine (one slot) and InkSlots allocate them
                            n_ctx, ctx_given, n_slots, argv[1]);
        }
        if (mc.arch == Arch::QWEN35 && mc.qwen.qwen4 && !bmax_given) bmax = n_slots;   // Qwen4 batches all its slots (up to 8)
        if (mc.arch == Arch::QWEN35) {   // the MTP head (built-in, --mtp-file, or a matching mtp-*.gguf next to the model)
            const MtpHead hd = resolve_mtp_head(argv[1], ff, mc.qwen, mtp_file);
            MtpSettings ms{};
            fprintf(stderr, "g9-server: %s\n",
                    mtp_settings(hd, mc.qwen.has_mtp || !hd.path.empty(), mtp_d, gap_arg, vocab_arg, false, true, ms).c_str());
            joint_on = mc.qwen.qwen4 && !hd.path.empty() && hd.gap > 0 && gap_arg < 0 && !getenv("G9_MTP_GAP") && DraftStop::joint();
            if (joint_on) fprintf(stderr, "g9-server: drafts: as long as they are likely all right (G9_MTP_JOINT=0: the head file's gap)\n");
            mtp_d = ms.depth; mtp_gap = ms.gap; draft_vocab = ms.vocab; spec_on = ms.spec; mtp_file = mtp_d > 0 ? hd.path : "";
            // G9_MTP_CLAMP (default 1; audit 2): one verify checks at most NMAX tokens, so NMAX - 1 drafts (g9-gen refuses more).
            // A fixed depth of NMAX or more (upstream's NMAX 8: --mtp 8; this fork's NMAX 24: --mtp 24) wrote past an MTP cycle's
            // arrays (NM = NMAX entries), and every cycle failed (forward_n throws)
            if (mtp_d >= Qwen35::NMAX && (!getenv("G9_MTP_CLAMP") || atoi(getenv("G9_MTP_CLAMP")) != 0)) {
                fprintf(stderr, "g9-server: --mtp %d: a cycle checks at most %d drafts, so depth %d\n", mtp_d, Qwen35::NMAX - 1, Qwen35::NMAX - 1);
                mtp_d = Qwen35::NMAX - 1;
            }
            if (const char * sa = getenv("G9_SPEC_ADAPT"); mtp_d > 2 && (sa ? atoi(sa) != 0 : mc.qwen.qwen4 && spec_on))
                fprintf(stderr, "g9-server: --mtp %d: the speculation controller drafts 1 or 2 tokens a cycle and the long lookup is off "
                                "(--mtp auto: the head file's depth; G9_SPEC_ADAPT=0: depth %d)\n", mtp_d, mtp_d);
        }
        if (mc.arch == Arch::QWEN35 && mc.qwen.qwen4 && n_slots > 1 && getenv("G9_KV_HOST") && atoi(getenv("G9_KV_HOST")))
            setenv("G9_KV_SLOTS", "4096", 0);   // host KV: a smaller VRAM block cache a slot (the fit and the model read it)
        if (mc.arch == Arch::QWEN35)
        {
            share_slots();
            fit_replicas([&](size_t) {
                struct stat sd;
                if (!dflash_path.empty() && stat(dflash_path.c_str(), &sd) == 0) fit_extra = DFlash2::vram_bytes((size_t) sd.st_size, per);
                n_ctx = fit_qwen_ctx(ff, mc.qwen, mtp_d > 0, kv_q8, ckpt_vram_per_slot(per), mtp_file, n_ctx, ctx_given, per, argv[1]);
            });
        }
    } catch (const std::exception & e) { fprintf(stderr, "g9-server: %s\n", e.what()); return 1; }
    if (stopping.load()) return 0;
    std::unique_ptr<GenEngine> engp;
    try {
        if (rep.groups.size() > 1)
            engp = std::make_unique<Cards>(argv[1], rep, arch, n_ctx, per, split_env.get(), [&](size_t i, int base) -> std::unique_ptr<GenEngine> {
                const int home = rep.groups[i][0];
                if (arch == Arch::NEMOCHONK) return std::make_unique<NemoEngine>(argv[1], n_ctx, nemo, mtp_d);
                if (arch == Arch::GLIMMER) {
                    g_pf.set_base(home, base);
                    if (per > 1) return std::make_unique<GlimmerSlots>(argv[1], n_ctx, dflash_path, dfl_n_max, per, gl_kv);
                    return std::make_unique<GlimmerEngine>(argv[1], n_ctx, dflash_path, dfl_n_max, gl_kv);
                }
                auto e = std::make_unique<Engine>(argv[1], n_ctx, mtp_d, mtp_file, kv_q8, per, std::min(bmax, per), home);
                e->set_slot_base(base);
                return e;
            });
        else if (arch == Arch::GLIMMER && n_slots > 1) engp = std::make_unique<GlimmerSlots>(argv[1], n_ctx, dflash_path, dfl_n_max, n_slots, gl_kv);
        else if (arch == Arch::GLIMMER) engp = std::make_unique<GlimmerEngine>(argv[1], n_ctx, dflash_path, dfl_n_max, gl_kv);
        else if (arch == Arch::INKLING && n_slots > 1) engp = std::make_unique<InkSlots>(argv[1], n_ctx, kv_q8, n_slots, ink_dev);
        else if (arch == Arch::INKLING) engp = std::make_unique<InkEngine>(argv[1], n_ctx, kv_q8, ink_dev);
        else if (arch == Arch::FLINT) engp = std::make_unique<FlintEngine>(argv[1], n_ctx, ink_dev);
        else if (cascade) engp = std::make_unique<SoloEngine>(argv[1], n_ctx, ink_dev);
        else if (arch == Arch::GEMMA4) engp = std::make_unique<Gemma4Engine>(argv[1], n_ctx, ink_dev, mtp_file, mtp_d, mtp_gap);
        else if (arch == Arch::NEMOCHONK) engp = std::make_unique<NemoEngine>(argv[1], n_ctx, nemo, mtp_d);
        else engp = std::make_unique<Engine>(argv[1], n_ctx, mtp_d, mtp_file, kv_q8, n_slots, bmax, rep.groups.empty() ? 0 : rep.groups[0][0]);
        // every card in use, a line each; one card: the current one
        const std::vector<int> used = rep.groups.size() > 1 ? rep.all() : split_cards(arch);
        if (used.empty()) print_vram_use("g9-server"); else print_vram_use("g9-server", used);
    } catch (const std::exception & e) { fprintf(stderr, "g9-server: %s\n", e.what()); return 1; }
    if (stopping.load()) return 0;
    GenEngine & eng = *engp;
    Text & tx = *eng.tx;
    const bool ink_chat = tx.inkling_chat();   // Inkling-family reply blocks and reasoning_effort (Text::inkling_parse)
    std::unique_ptr<Vision> vis;   // --mmproj: image input; encoding is serialised (one mtmd context)
    std::mutex vis_mu;
    const bool glim = arch == Arch::GLIMMER;
    std::unique_ptr<GlimmerImages> gvis;   // Muse Glimmer --mmproj: its own encoder (GlimmerVisionEncoder, CPU or card), not mtmd
    if (split_env) split_env->use(rep.var_of(0, arch), rep.groups[0]);   // the vision tower goes on the first replica's cards
    if (!mmproj.empty() && glim) {
        if (!GlimmerImages::is_glimmer(mmproj)) {
            fprintf(stderr, "g9-server: --mmproj %s: projector type \"%s\", not muse-glimmer-1.5\n", mmproj.c_str(),
                    g9::GlimmerVisionEncoder::probe_projector_type(mmproj).c_str());
            return 1;
        }
        try { gvis = std::make_unique<GlimmerImages>(mmproj); } catch (const std::exception & e) { fprintf(stderr, "g9-server: %s\n", e.what()); return 1; }
    } else if (!mmproj.empty()) vis = std::make_unique<Vision>(mmproj, tx);
    split_env.reset();
    // Muse Glimmer's system prompt has "Current date: D.": fixed at start (G9_GL_DATE: another date, "" none), so a cached
    // prompt is not lost at midnight
    std::string glim_date;
    {
        const time_t now = time(nullptr);
        struct tm lt{};
        localtime_r(&now, &lt);
        char b[32];
        strftime(b, sizeof b, "%Y-%m-%d", &lt);
        glim_date = getenv("G9_GL_DATE") ? getenv("G9_GL_DATE") : b;
    }
    const std::string arch_name = cascade ? "nemotron_h_moe" : arch == Arch::INKLING ? "inkling" : glim ? "muse-glimmer" : arch == Arch::FLINT ? "flint" : arch == Arch::NEMOCHONK ? "nemochonk" : arch == Arch::GEMMA4 ? "gemma4" : "qwen35";
    g9diag::Diag diag({argv[1], alias, arch_name, cascade ? cascade_kv_name(cascade_kv_env()) : glim ? fit_glimmer_kv_name(gl_kv) : arch == Arch::NEMOCHONK ? fit_nemo_kv_name(nemo.kv) : kv_q8 ? "q8_0" : "f16", mmproj, n_ctx, eng.n_slots(), mtp_d,
                       eng.kv_host(), think_default});
    diag.start([] { return g_met.inflight.load() > 0; });
    const int64_t model_bytes = file_size(argv[1]);
    std::string digest;   // Ollama lists a sha256 digest: a stable stand-in from the path and size (no hashing of GBs)
    {
        uint64_t h = 1469598103934665603ull;
        const std::string k = std::string(argv[1]) + "#" + std::to_string(model_bytes);
        for (int r = 0; r < 4; ++r) {
            for (unsigned char c : k) { h ^= c; h *= 1099511628211ull; }
            h ^= (uint64_t) r; h *= 1099511628211ull;
            char b[17]; snprintf(b, sizeof b, "%016llx", (unsigned long long) h); digest += b;
        }
    }

    // ---- error bodies in each API's own format (by path)
    auto oai_err = [](httplib::Response & res, int st, const std::string & msg, const char * type = "invalid_request_error") {
        res.status = st;
        res.set_content(json{{"error", {{"message", msg}, {"type", type}, {"code", st}}}}.dump(), "application/json");
    };
    auto ollama_err = [](httplib::Response & res, int st, const std::string & msg) {
        res.status = st;
        res.set_content(json{{"error", msg}}.dump(), "application/json");
    };
    auto anth_err = [](httplib::Response & res, int st, const std::string & msg, const char * type = "invalid_request_error") {
        res.status = st;
        res.set_content(g9api::anth_error(type, msg).dump(), "application/json");
    };
    auto api_of = [](const std::string & path) {   // 'o'penai, o'l'lama, 'a'nthropic
        if (path.rfind("/api/", 0) == 0) return 'l';
        if (path.rfind("/v1/messages", 0) == 0) return 'a';
        return 'o';
    };

    httplib::Server svr;
    if (!staged_nemo) g9guard::install();
    httplib::Server::HandlerWithResponse auth;
    if (!api_key.empty())   // every route but /health needs "Authorization: Bearer KEY" or "x-api-key: KEY" (compared in constant time)
        auth = [&](const httplib::Request & rq, httplib::Response & res) {
            if (rq.path == "/health") return httplib::Server::HandlerResponse::Unhandled;
            auto same = [](const std::string & h, const std::string & want) {
                unsigned diff = (unsigned) (h.size() ^ want.size());
                for (size_t i = 0; i < want.size(); ++i) diff |= (unsigned) (unsigned char) want[i] ^ (unsigned) (i < h.size() ? (unsigned char) h[i] : 0);
                return diff == 0;
            };
            if (same(rq.get_header_value("Authorization"), "Bearer " + api_key) || same(rq.get_header_value("x-api-key"), api_key))
                return httplib::Server::HandlerResponse::Unhandled;
            const char a = api_of(rq.path);
            if (a == 'l') ollama_err(res, 401, "invalid or missing API key");
            else if (a == 'a') anth_err(res, 401, "invalid or missing API key", "authentication_error");
            else {
                res.status = 401;
                res.set_content("{\"error\":{\"message\":\"invalid or missing API key\",\"type\":\"invalid_request_error\",\"code\":\"invalid_api_key\"}}",
                                "application/json");
            }
            return httplib::Server::HandlerResponse::Handled;
        };
    else if (host != "127.0.0.1" && host != "localhost" && host != "::1")
        fprintf(stderr, "g9-server: warning: listening on %s with no --api-key; anyone who can reach this port can use it\n", host.c_str());
    // full, stuck, stopping: g9-server-guard.h
    const int queue_max = g9guard::env_int("G9_QUEUE_MAX", 256), stall_s = g9guard::env_int("G9_HEALTH_STALL", 300);
    const int places_max = queue_max ? eng.n_slots() + queue_max : 0;
    svr.set_pre_routing_handler([&](const httplib::Request & rq, httplib::Response & res) {
        using R = httplib::Server::HandlerResponse;
        if (auth && auth(rq, res) == R::Handled) return R::Handled;
        const bool stop = g9guard::stopping || stopping.load();
        if (rq.path == "/health" || (!stop && !g9api::generates(rq.method, rq.path))) return R::Unhandled;
        if (!stop && g9guard::enter(places_max)) return R::Unhandled;
        const std::string m = stop ? "the server is stopping" : "the server is busy: " + std::to_string(queue_max) + " requests are already waiting; try again shortly";
        res.set_header("Retry-After", "5");
        const char a = api_of(rq.path);
        if (a == 'l') ollama_err(res, 503, m);
        else if (a == 'a') anth_err(res, stop ? 503 : 529, m, "overloaded_error");
        else oai_err(res, stop ? 503 : 429, m, stop ? "server_error" : "rate_limit_error");
        return R::Handled;
    });
    svr.set_post_routing_handler([](const httplib::Request &, httplib::Response & res) {
        if (!g9guard::holds) return;
        if (!res.content_provider_) { g9guard::leave(); return; }   // the answer is ready; a stream keeps its place to the end
        res.content_provider_resource_releaser_ = [old = std::move(res.content_provider_resource_releaser_)](bool ok) { if (old) old(ok); g9guard::leave(); };
    });
    if (places_max)   // a thread for every request that may wait, and some for /health, /metrics and the rest
        svr.new_task_queue = [places_max] {
            const size_t n = CPPHTTPLIB_THREAD_POOL_COUNT;
            return new httplib::ThreadPool(n, std::max(n * 4, (size_t) places_max + 32));
        };
    rag.routes(svr);   // /v1/embeddings, /v1/rerank: 501 "not enabled" without --embed / --rerank
    // unknown paths: 404 in the path's API format
    svr.set_error_handler([&](const httplib::Request & rq, httplib::Response & res) {
        if (res.status != 404 || !res.body.empty()) return;
        const char a = api_of(rq.path);
        const std::string m = "no such endpoint: " + rq.method + " " + rq.path;
        if (a == 'l') ollama_err(res, 404, m);
        else if (a == 'a') anth_err(res, 404, m, "not_found_error");
        else oai_err(res, 404, m, "not_found_error");
    });
    // an exception a handler did not catch: logged, and a 500 in the path's API format (not httplib's empty body)
    svr.set_exception_handler([&](const httplib::Request & rq, httplib::Response & res, std::exception_ptr ep) {
        std::string m = "internal error";
        try { if (ep) std::rethrow_exception(ep); } catch (const std::exception & e) { m += std::string(": ") + e.what(); } catch (...) {}
        fprintf(stderr, "g9-server: %s %s: %s\n", rq.method.c_str(), rq.path.c_str(), m.c_str());
        const char a = api_of(rq.path);
        if (a == 'l') ollama_err(res, 500, m);
        else if (a == 'a') anth_err(res, 500, m, "api_error");
        else oai_err(res, 500, m, "server_error");
    });
    svr.Get("/", [](const httplib::Request &, httplib::Response & res) { res.set_content("{\"status\":\"ok\"}", "application/json"); });
    svr.Get("/health", [stall_s](const httplib::Request &, httplib::Response & res) {
        const bool stop = g9guard::stopping || stopping.load();
        const int s = g9guard::stalled_s(g_met.inflight.load(), stall_s);
        if (stop || s) res.status = 503;
        res.set_content((stop ? json{{"status", "stopping"}} : s ? json{{"status", "stuck"}, {"seconds", s}} : json{{"status", "ok"}}).dump(), "application/json");
    });
    svr.Get("/slots", [&](const httplib::Request &, httplib::Response & res) {
        res.set_content(eng.slots_json().dump(), "application/json");
    });
    diag.routes(svr);
    svr.Get("/metrics", [&](const httplib::Request &, httplib::Response & res) {
        std::string s;
        auto put = [&s](const char * name, const char * type, const char * help, double v) {
            char b[384];
            snprintf(b, sizeof b, "# HELP %s %s\n# TYPE %s %s\n%s %.10g\n", name, help, name, type, name, v);
            s += b;
        };
        {
            std::lock_guard<std::mutex> lk(g_met.mu);
            const Metrics & m = g_met;
            put("llamacpp:prompt_tokens_total", "counter", "Prompt tokens processed (a reused prefix is not counted).", (double) m.n_prompt);
            put("llamacpp:prompt_seconds_total", "counter", "Prompt processing time.", m.t_prompt);
            put("llamacpp:tokens_predicted_total", "counter", "Generated tokens.", (double) m.n_gen);
            put("llamacpp:tokens_predicted_seconds_total", "counter", "Generation time.", m.t_gen);
            put("llamacpp:prompt_tokens_seconds", "gauge", "Average prompt throughput (tokens/s).", m.t_prompt > 0 ? m.n_prompt / m.t_prompt : 0.0);
            put("llamacpp:predicted_tokens_seconds", "gauge", "Average generation throughput (tokens/s).", m.t_gen > 0 ? m.n_gen / m.t_gen : 0.0);
            put("ruby_prompt_tokens_reused_total", "counter", "Prompt tokens taken from the kept prefix instead of processed.", (double) m.n_reused);
            put("ruby_requests_total", "counter", "Finished requests.", (double) m.req_ok);
            put("ruby_request_errors_total", "counter", "Requests that ended with an error.", (double) m.req_err);
        }
        g9_append_wave26_metrics(
            s,
            g_met.grammar_jump_tokens.load(std::memory_order_relaxed),
            g_met.grammar_filter_trimmed.load(std::memory_order_relaxed),
            g_met.tree_verify_cycles.load(std::memory_order_relaxed),
            g_met.tree_alt_recoveries.load(std::memory_order_relaxed),
            g_met.paged_kv_prefix_tokens.load(std::memory_order_relaxed));
        const int inf = g_met.inflight.load();
        put("llamacpp:requests_processing", "gauge", "Requests running.", std::min(inf, eng.n_slots()));
        put("llamacpp:requests_deferred", "gauge", "Requests waiting for a slot.", std::max(0, inf - eng.n_slots()));
        if (inf <= 0) g_pf.clear();   // nothing in flight: no read is running, whatever an engine missed
        g_pf.text(s, eng.n_slots());   // ruby_prefill_*: one HELP / TYPE a metric, unlabelled + {slot="N"} samples
        put("ruby_ctx_tokens", "gauge", "Context length of a slot.", n_ctx);
        put("ruby_slots", "gauge", "Slots.", eng.n_slots());
        put("ruby_kv_host", "gauge", "1 if the KV cache is in host RAM (--kv-host / G9_KV_HOST).", eng.kv_host() ? 1 : 0);
        size_t fr = 0, tot = 0;
        if (hipMemGetInfo(&fr, &tot) == hipSuccess) {
            put("ruby_vram_used_bytes", "gauge", "VRAM in use on the GPU.", (double) (tot - fr));
            put("ruby_vram_total_bytes", "gauge", "VRAM on the GPU.", (double) tot);
        }
        res.set_content(s, "text/plain; version=0.0.4");
    });
    svr.Get("/v1/models", [&](const httplib::Request &, httplib::Response & res) {
        // OpenAI's fields, plus the ones the Anthropic SDK reads (type, display_name, created_at, has_more)
        json m = {{"id", alias}, {"object", "model"}, {"created", (int64_t) time(nullptr)}, {"owned_by", "ruby"},
                  {"type", "model"}, {"display_name", alias}, {"created_at", g9api::rfc3339_now()}, {"n_ctx", n_ctx}};
        json j = {{"object", "list"}, {"data", json::array({m})}, {"has_more", false}, {"first_id", alias}, {"last_id", alias}};
        if (vis) j["data"][0]["meta"] = video_meta(*vis, video_def);   // --mmproj only: what media it reads
        if (gvis) j["data"][0]["meta"] = json{{"vision", true}, {"video", false}};
        if (json r = eng.replicas_json(); !r.empty()) j["data"][0]["meta"]["replicas"] = std::move(r);   // --cards 'a,b;c,d'
        rag.model_entries(j["data"]);
        res.set_content(j.dump(), "application/json");
    });

    // ---- an OpenAI chat body -> Prep (throws on a bad request: the caller answers 400)
    auto sampler_from = [&sp_def](const json & body, GenReq & g) {
        g.sp.temp = body.value("temperature", sp_def.temp);
        g.sp.top_p = body.value("top_p", sp_def.top_p);
        g.sp.top_k = body.value("top_k", sp_def.top_k);
        g.sp.min_p = body.value("min_p", sp_def.min_p);
        g.sp.pres_pen = body.value("presence_penalty", sp_def.pres_pen);
        g.sp.freq_pen = body.value("frequency_penalty", sp_def.freq_pen);
        g.sp.rep_pen = body.value("repeat_penalty", body.value("repetition_penalty", sp_def.rep_pen));
        g.sp.pen_last_n = body.value("repeat_last_n", sp_def.pen_last_n);
        if (!(g.sp.rep_pen > 0.f)) throw std::invalid_argument("repeat_penalty must be above 0");
        if (!(std::fabs(g.sp.pres_pen) <= 2.f) || !(std::fabs(g.sp.freq_pen) <= 2.f))
            throw std::invalid_argument("presence_penalty and frequency_penalty must be between -2 and 2");
        if (body.contains("seed") && body["seed"].is_number_integer()) g.sp.seed = (uint32_t) body["seed"].get<int64_t>();
        g.max_tokens = body.value("max_completion_tokens", body.value("max_tokens", 8192));
        if (g.max_tokens < 1) throw std::invalid_argument("max_tokens must be at least 1");
        if (body.contains("stop")) {
            if (body["stop"].is_string()) g.stop.push_back(body["stop"].get<std::string>());
            else if (body["stop"].is_array()) for (auto & s : body["stop"]) g.stop.push_back(s.get<std::string>());
            else throw std::invalid_argument("stop must be a string or a list of strings");
        }
    };
    // --sys-checkpoint: where the system prompt and tools end in a prompt's tokens. The template is rendered again with the
    // first other message's text changed; the boundary is where the two token lists part (inside that message's header,
    // the same for every conversation with this system prompt and tools). 0 when there is nothing before that message,
    // or under 256 tokens.
    // sys_boundary renders the whole conversation again and tokenizes it to find one boundary that depends only on the
    // system messages, the tools, the first other message and the settings. The answer is kept under exactly those
    // (G9_SYS_CACHE=0: off) and reused when the prompt's tokens up to just past the boundary are also the same as when it
    // was found, so it is the boundary the render would give.
    struct SysHit { std::string key; std::vector<int32_t> head; int b; };
    static std::mutex sys_mu;
    static std::list<SysHit> sys_lru;
    static const bool sys_cache = !getenv("G9_SYS_CACHE") || atoi(getenv("G9_SYS_CACHE")) != 0;
    auto sys_boundary = [&](common_chat_templates_inputs in, const std::set<std::string> & not_listed, const std::vector<int32_t> & toks) -> int {
        size_t i = 0;
        while (i < in.messages.size() && (in.messages[i].role == "system" || in.messages[i].role == "developer")) ++i;
        if (i >= in.messages.size() || (i == 0 && in.tools.empty())) return 0;
        std::string key;
        if (sys_cache) {
            for (size_t k = 0; k <= i; ++k) { key += in.messages[k].to_json_oaicompat().dump(); key += '\x1e'; }
            for (const auto & t : in.tools) { key += t.name; key += '\x1f'; key += t.description; key += '\x1f'; key += t.parameters; key += t.defer_loading ? "1" : "0"; key += '\x1e'; }
            for (const auto & nl : not_listed) { key += nl; key += '\x1f'; }
            key += '\x1e';
            char fl[64];
            snprintf(fl, sizeof fl, "%d%d%d%d%d%d%d", (int) in.add_generation_prompt, (int) in.continue_final_message, (int) in.tool_choice,
                     (int) in.parallel_tool_calls, (int) in.reasoning_format, (int) in.enable_thinking, (int) in.force_pure_content);
            key += fl;
            for (const auto & kv : in.chat_template_kwargs) { key += kv.first; key += '='; key += kv.second; key += '\x1e'; }
            const std::time_t tt = std::chrono::system_clock::to_time_t(in.now);
            std::tm tm{}; localtime_r(&tt, &tm);
            char day[16]; strftime(day, sizeof day, "%Y-%m-%d", &tm);
            key += day; key += in.grammar; key += in.json_schema;
            std::lock_guard<std::mutex> lk(sys_mu);
            for (auto it = sys_lru.begin(); it != sys_lru.end(); ++it) {
                if (it->key != key || toks.size() < it->head.size() || !std::equal(it->head.begin(), it->head.end(), toks.begin())) continue;
                sys_lru.splice(sys_lru.begin(), sys_lru, it);
                const int b = sys_lru.front().b;
                if (getenv("G9_SYS_CHECKPOINT_LOG")) fprintf(stderr, "g9-server: sys checkpoint at %d of %zu tokens (kept)\n", b, toks.size());
                return b >= 256 && b < (int) toks.size() - 1 ? b : 0;
            }
        }
        common_chat_msg & mm = in.messages[i];
        if (!mm.content.empty()) mm.content.insert(0, "~#");
        else if (!mm.content_parts.empty()) mm.content_parts[0].text.insert(0, "~#");
        else return 0;
        const auto t0 = clk::now();
        const std::vector<int32_t> alt = tx.prompt_tokens(g9api::apply_tools(tx.templates(), in, not_listed));
        const size_t lim = std::min(alt.size(), toks.size());
        const int b = (int) (std::mismatch(toks.begin(), toks.begin() + lim, alt.begin()).first - toks.begin());
        if (getenv("G9_SYS_CHECKPOINT_LOG"))
            fprintf(stderr, "g9-server: sys checkpoint at %d of %zu tokens (%.1f ms)\n", b, toks.size(),
                    std::chrono::duration<double, std::milli>(clk::now() - t0).count());
        if (sys_cache && (size_t) b < toks.size()) {   // kept with the prompt's tokens through the first one that differs
            std::lock_guard<std::mutex> lk(sys_mu);
            sys_lru.push_front(SysHit{key, std::vector<int32_t>(toks.begin(), toks.begin() + b + 1), b});
            if (sys_lru.size() > 16) sys_lru.pop_back();
        }
        return b >= 256 && b < (int) toks.size() - 1 ? b : 0;
    };
    // Muse Glimmer encodes a prompt's images inside prepare(), seconds each: the client's socket is watched from here on (as
    // run_whole does later) and prepare() throws ReadGone at the next image once it has left
    using Gone = std::shared_ptr<std::atomic<bool>>;
    auto watch_client = [&](const httplib::Request & rq, const Gone & gone) -> std::unique_ptr<KeepAlive> {
        if (!gvis || !whole_probe()) return nullptr;
        return std::make_unique<KeepAlive>([](const char *, size_t) { return true; }, std::chrono::milliseconds(0), "", gone,
                                           [&rq] { return !rq.is_connection_closed(); });
    };
    auto client_left = [](httplib::Response & res) {
        fprintf(stderr, "g9-server: the client left while its images were encoded: request dropped (the finished ones are kept)\n");
        res.status = 499;
    };
    // the client's thinking budget and closing sentence (else G9_THINK_WRAP's), for a request whose thinking may be closed early
    auto budget_from = [](const json & body, GenReq & g) {
        g.think_room = true;
        static const std::string msg = getenv("G9_THINK_WRAP") && *getenv("G9_THINK_WRAP") ? getenv("G9_THINK_WRAP") : "I have thought about this long enough; time to give my answer.";
        g.think_msg = body.contains("reasoning_budget_message") && body["reasoning_budget_message"].is_string() && body["reasoning_budget_message"].get<std::string>().size() <= 2000 ? body["reasoning_budget_message"].get<std::string>() : msg;
        for (const char * k : {"reasoning_budget_tokens", "thinking_token_budget", "thinking_budget", "thinking_budget_tokens"})
            if (body.contains(k) && body[k].is_number_integer() && body[k].get<int64_t>() > 0) { g.think_max = (int) std::min<int64_t>(body[k].get<int64_t>(), 1 << 30); break; }
    };
    // Thinking on or off, and the reasoning_effort (null: none). The request's word first, then --chat-template-kwargs', then
    // --no-think. A default never argues with the request: a default effort is left out where the request (or a default)
    // turns the thinking off, and one that means "off" where the request turns it on. think_set: the request said on or off
    auto thinking_from = [&](const json & body, bool & think, bool & think_set) {
        const json kw = body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object() ? body["chat_template_kwargs"] : json::object();
        const auto def = default_template_kwargs();
        think = think_default; think_set = false;
        if (const auto it = def.find("enable_thinking"); it != def.end()) think = json::parse(it->second).get<bool>();
        if (kw.contains("enable_thinking")) { think = kw["enable_thinking"].get<bool>(); think_set = true; }
        if (body.contains("enable_thinking")) { think = body["enable_thinking"].get<bool>(); think_set = true; }
        json re;
        if (body.contains("reasoning_effort")) re = body["reasoning_effort"];
        if (kw.contains("reasoning_effort")) re = kw["reasoning_effort"];
        if (const auto it = def.find("reasoning_effort"); re.is_null() && think && it != def.end()) {
            re = json::parse(it->second);
            std::string w = re.is_string() ? re.get<std::string>() : "";
            for (auto & c : w) c = (char) tolower((unsigned char) c);
            if (think_set && (w == "none" || w == "off" || (re.is_number() && re.get<double>() == 0))) re = nullptr;
        }
        return re;
    };
    auto prepare = [&](json body, const Gone & gone = nullptr) {
        Prep p;
        GenReq & g = p.g;
        g9api::drop_nulls(body);
        if (!body.is_object()) throw std::invalid_argument("the request body must be a JSON object");
        // tool_choice naming one function: offer only that tool, and require a call
        if (body.contains("tool_choice") && body["tool_choice"].is_object()) {
            const json & tc = body["tool_choice"];
            const std::string name = tc.contains("function") && tc["function"].is_object() ? tc["function"].value("name", "") : "";
            if (name.empty()) throw std::invalid_argument("tool_choice: an object needs function.name");
            json keep = json::array();
            if (body.contains("tools") && body["tools"].is_array())
                for (auto & t : body["tools"]) if (t.contains("function") && t["function"].value("name", "") == name) keep.push_back(t);
            if (keep.empty()) throw std::invalid_argument("tool_choice names a function that is not in tools: " + name);
            body["tools"] = keep;
            body["tool_choice"] = "required";
        }
        const json schema = g9api::response_schema(body.contains("response_format") ? body["response_format"] : json());
        if (glim) {   // Muse Glimmer: its own renderer and reply parser (src/text/glimmer_chat), no Jinja
            namespace gl = g9::glimmer;
            const json msgs = body.at("messages");
            if (!msgs.is_array()) throw std::invalid_argument("messages must be a list");
            json tools = body.contains("tools") && body["tools"].is_array() ? body["tools"] : json::array();
            const std::string tchoice = body.contains("tool_choice") && body["tool_choice"].is_string() ? body["tool_choice"].get<std::string>() : "auto";
            if (tchoice == "none") tools = json::array();
            // G9_TOOL_GRAMMAR=0: sample tool calls unconstrained
            const bool tool_gmr = !(getenv("G9_TOOL_GRAMMAR") && atoi(getenv("G9_TOOL_GRAMMAR")) == 0);
            if (tchoice == "required" && !tools.empty() && !tool_gmr) {
                static std::once_flag once;
                std::call_once(once, [] { fprintf(stderr, "g9-server: Muse Glimmer: tool_choice required is not enforced (G9_TOOL_GRAMMAR=0): the model may answer in text\n"); });
            }
            gl::RenderOptions ro;
            ro.current_date = glim_date;
            ro.deferred = gl::DeferMode::Omit;   // defer_loading tools: not in the system prompt (Claude Code's cache stays)
            if (!schema.is_null()) ro.response_format = json{{"type", "json_schema"}, {"json_schema", {{"schema", schema}}}};
            bool think, think_set;
            json re = thinking_from(body, think, think_set);
            if (re.is_number()) {   // the Inkling 0 .. 0.99 scale: 0 off, above 0 medium
                const double v = re.get<double>();
                if (!(v >= 0 && v < 1)) throw std::invalid_argument("reasoning_effort as a number must be from 0 to 0.99");
                re = v > 0 ? "medium" : "none";
            }
            if (!re.is_null()) {
                if (!re.is_string()) throw std::invalid_argument("reasoning_effort must be a string or a number");
                const gl::EffortChoice ec = gl::effort_from_client(re.get<std::string>());   // invalid_argument: a 400
                if (think_set && think == ec.off)
                    throw std::invalid_argument("enable_thinking " + std::string(think ? "true" : "false") + " conflicts with reasoning_effort " + re.get<std::string>());
                ro.effort = ec.level;
                ro.no_think = ec.off;
            } else if (!think) { ro.effort = gl::Effort::Low; ro.no_think = true; }
            const gl::Rendered rd = gl::render(msgs, tools, ro);
            p.toks = tx.tokenize(rd.prompt, false, true);   // the prompt carries <|begin_of_text|> itself
            g.gl_recipient = rd.prefilled_recipient;
            // the reply's grammar, from its first token on (its reasoning is free text in it): not lazy
            gl::GrammarOptions go;
            go.prefilled_recipient = rd.prefilled_recipient;
            go.required = tchoice == "required";
            go.parallel_tool_calls = body.value("parallel_tool_calls", true);
            const std::string gmr = gl::reply_grammar(schema, tools, go, tool_gmr, [](const json & s) { return json_schema_to_grammar(common_json::parse(s.dump())); });
            if (!gmr.empty()) {
                auto gp = std::make_shared<common_chat_params>();
                gp->grammar = gmr;
                gp->grammar_lazy = false;
                g.grammar = gp;
            }
            // The client's thinking budget holds by default; G9_THINK_ROOM=1 also keeps room for the answer in every reply, 0 ignores both
            static const char * const room_env = getenv("G9_THINK_ROOM");
            if (!room_env || atoi(room_env) != 0) {
                budget_from(body, g);
                g.think_room = room_env || g.think_max > 0;
                if (g.think_room) {
                    g.gl_wrap = tx.tokenize(gl::think_wrap_text(g.think_msg), false, false);
                    for (int32_t t : tx.tokenize(gl::think_wrap_close(!tools.empty()), false, true)) g.gl_wrap.push_back(t);
                }
            }
            // images: each <|patch|> becomes <|image_start|>, the image's rows (negative ids from its SHA-256), <|image_end|>
            size_t npatch = 0;
            for (int32_t t : p.toks) npatch += t == gl::tok::kPatch;
            for (int32_t t : p.toks) if (t == gl::tok::kVideo) throw std::invalid_argument("video input is not supported for Muse Glimmer yet (images only)");
            if (npatch != rd.media.size()) throw std::runtime_error("internal: " + std::to_string(npatch) + " image placeholders for " + std::to_string(rd.media.size()) + " images");
            if (npatch) {
                if (!gvis) throw std::invalid_argument("image input needs the server started with --mmproj (the Muse Glimmer projector)");
                std::vector<int32_t> out;
                size_t mi = 0;
                int hits = 0;
                double enc_ms = 0;
                const auto te = clk::now();
                const auto left = [&] { if (gone && gone->load(std::memory_order_relaxed)) throw ReadGone(); };
                for (int32_t t : p.toks) {
                    if (t != gl::tok::kPatch) { out.push_back(t); continue; }
                    left();
                    std::string id;
                    bool hit = false;
                    double ms = 0;
                    const GlimmerImages::Ent e = gvis->rows(GlimmerImages::part_bytes(rd.media[mi++]), id, hit, ms);
                    hits += hit; enc_ms += ms;
                    uint64_t h = 1469598103934665603ull;   // FNV-1a of the image id and its row count, then one id a row
                    for (unsigned char c : id) { h ^= c; h *= 1099511628211ull; }
                    for (int k = 0; k < 4; ++k) { h ^= (unsigned char) (e.n >> (8 * k)); h *= 1099511628211ull; }
                    const std::vector<int32_t> sp = gl::image_tokens(e.n, -1);
                    ImgSpan im;
                    im.seq = true; im.nx = e.n; im.ny = 1; im.id = id; im.embd = e.rows;
                    for (size_t k = 0; k < sp.size(); ++k) {
                        if (sp[k] >= 0) { out.push_back(sp[k]); continue; }
                        if (im.at == 0) im.at = (int) out.size();
                        const int r0 = (int) out.size() - im.at;
                        out.push_back(-1 - (int32_t) (((h + (uint64_t) r0 * 0x9E3779B97F4A7C15ull) >> 33) & 0x3FFFFFFF));
                    }
                    g.imgs.push_back(im);
                }
                left();
                p.toks.swap(out);
                g.enc_hits = hits;
                fprintf(stderr, "g9-server: %zu image%s (%d from the encoder cache) in %.0f ms (Muse Glimmer encoder on the %s, %.0f ms encoding), %zu prompt tokens\n",
                        npatch, npatch == 1 ? "" : "s", hits, std::chrono::duration<double, std::milli>(clk::now() - te).count(),
                        gvis->enc->on_gpu() ? "GPU" : "CPU", enc_ms, p.toks.size());   // (an image the card failed on: its own line says CPU)
            }
            if (body.value("logprobs", false)) {
                const int n = body.value("top_logprobs", 0);
                if (n < 0 || n > 20) throw std::invalid_argument("top_logprobs must be 0 .. 20");
                g.logprobs = n;
            }
            p.stream = body.value("stream", false);
            sampler_from(body, g);
            for (auto & s : gl::stop_strings()) g.stop.push_back(s);   // the model opening another role's message
            gl::ParseOptions po;
            po.tools = tools.empty() ? json() : tools;
            po.parallel_tool_calls = body.value("parallel_tool_calls", true);
            po.prefilled_recipient = rd.prefilled_recipient;
            auto to_msg = [](const gl::Msg & m) {
                common_chat_msg c;
                c.role = "assistant";
                c.content = m.content;
                c.reasoning_content = m.reasoning;
                for (auto & tc : m.tool_calls) { common_chat_tool_call x; x.name = tc.name; x.arguments = tc.arguments; c.tool_calls.push_back(x); }
                return c;   // tool call ids: given by the API layer (oai_message, the stream's first delta, AnthBlocks)
            };
            // the stream's steps give the whole reply so far each time: only what is new in it is read
            struct Live { gl::StreamParser sp; std::string fed; bool finished = false; };
            auto live = std::make_shared<Live>(Live{gl::StreamParser(po), "", false});
            p.parse = [po, to_msg, live](const std::string & text, bool partial) {
                if (live->finished || text.compare(0, live->fed.size(), live->fed) != 0) *live = Live{gl::StreamParser(po), "", false};   // not a longer one
                live->sp.feed(text.substr(live->fed.size()));
                live->fed = text;
                if (!partial) { live->sp.finish(); live->finished = true; }
                return to_msg(live->sp.msg());
            };
            p.consumed = [po](const std::string & text) { size_t e = std::string::npos; gl::parse(text, po, false, &e); return e; };
            return p;
        }
        common_chat_templates_inputs in;
        std::vector<VisionMedia> images;   // image / video file bytes, in prompt order
        json msgs = body.at("messages");
        if (!msgs.is_array()) throw std::invalid_argument("messages must be a list");
        for (auto & msg : msgs) {
            if (!msg.is_object() || !msg.contains("content") || !msg["content"].is_array()) continue;
            for (auto & part : msg["content"]) {
                if (part.is_object() && part.value("type", "") == "video_url") {
                    if (!vis) throw std::runtime_error("video input needs the server started with --mmproj");
                    images.push_back(video_part(part, video_def, video_dir, b64_decode));
                    part = json{{"type", "media_marker"}, {"text", vis->marker()}};
                    continue;
                }
                if (!part.is_object() || part.value("type", "") != "image_url") continue;
                if (!vis) throw std::runtime_error("image input needs the server started with --mmproj");
                const json & iu = part["image_url"];
                const std::string url = iu.is_string() ? iu.get<std::string>() : iu.value("url", "");
                const size_t comma = url.find(',');
                if (url.rfind("data:", 0) != 0 || comma == std::string::npos || url.substr(0, comma).find(";base64") == std::string::npos)
                    throw std::runtime_error("image_url: only base64 data: URLs are supported");
                images.push_back(VisionMedia{b64_decode(url.substr(comma + 1))});
                part = json{{"type", "media_marker"}, {"text", vis->marker()}};
            }
        }
        in.messages = common_chat_msgs_parse_oaicompat(common_json::parse(msgs.dump()));
        if (body.contains("tools") && !body["tools"].is_null()) in.tools = common_chat_tools_parse_oaicompat(common_json::parse(body["tools"].dump()));
        if (body.contains("tool_choice") && body["tool_choice"].is_string()) in.tool_choice = common_chat_tool_choice_parse_oaicompat(body["tool_choice"].get<std::string>());
        // parallel_tool_calls left out: what the template supports (the OpenAI default is true, and the Anthropic path
        // sends true unless disable_parallel_tool_use). 2.1.3 took false, so a request without the field got a grammar
        // that allows one call a turn. G9_PARALLEL_DEFAULT=0: false, as before
        static const bool par_tmpl = !getenv("G9_PARALLEL_DEFAULT") || atoi(getenv("G9_PARALLEL_DEFAULT")) != 0;
        const bool par_def = par_tmpl && common_chat_templates_get_caps(tx.templates()).value("supports_parallel_tool_calls", false);
        in.parallel_tool_calls = body.contains("parallel_tool_calls") && !body["parallel_tool_calls"].is_null()
                                     ? body["parallel_tool_calls"].get<bool>() : par_def;
        in.add_generation_prompt = true;
        in.use_jinja = true;
        in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        bool think, think_set;   // think_set: the request said (not the server default)
        json re = thinking_from(body, think, think_set);
        in.enable_thinking = think;
        {   // the template's other variables: the request's chat_template_kwargs over the defaults
            std::map<std::string, std::string> kw;
            if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object())
                for (const auto & [k, v] : body["chat_template_kwargs"].items()) kw[k] = v.dump();
            in.chat_template_kwargs = merge_template_kwargs(kw);
        }
        if (ink_chat) {   // the Inkling template reads reasoning_effort (none .. max or 0 .. 0.99), not enable_thinking
            if (re.is_null() && !think) re = 0;
            if (!re.is_null()) in.chat_template_kwargs["reasoning_effort"] = re.dump();
        } else if (!re.is_null()) {
            // other templates: the nearest value this one takes (a template raises on any other); an effort turns
            // thinking on, none / off turns it off, and a request that says the opposite is a 400
            // a number (the Inkling 0 .. 0.99 scale, which clients and the router send to every model): 0 is off, above 0 on
            if (re.is_number()) {
                const double v = re.get<double>();
                if (!(v >= 0 && v < 1)) throw std::invalid_argument("reasoning_effort as a number must be from 0 to 0.99");
                re = v > 0 ? "medium" : "none";
            }
            if (!re.is_string()) throw std::invalid_argument("reasoning_effort must be a string or a number");
            const EffortPick e = tx.effort_for(re.get<std::string>());
            if (think_set && think == e.off)
                throw std::invalid_argument("enable_thinking " + std::string(think ? "true" : "false") + " conflicts with reasoning_effort " + re.get<std::string>());
            in.enable_thinking = !e.off;
            if (!e.value.empty()) in.chat_template_kwargs["reasoning_effort"] = json(e.value).dump();
        }
        const bool ink_tools = ink_chat && !in.tools.empty() && in.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;
        // tool_choice required (or one named function): the reply must be a call
        const bool need_call = !in.tools.empty() && in.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED;
        // Qwen: the template's required grammar lets text come before the call (and then the model cannot stop);
        // instead its tool-call grammar (tool_choice auto) applies from the first answer token, not lazily
        if (need_call && !ink_chat) in.tool_choice = COMMON_CHAT_TOOL_CHOICE_AUTO;
        if (!schema.is_null() && !in.tools.empty() && !need_call && in.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE) {
            // the grammar below takes a call or the JSON answer and no other text. A model that is not told so finds its
            // answer blocked and calls a tool again, without end (codex exec --output-schema)
            const std::string say = "When you are done with the tools, or need none, give your final answer as JSON only, with no other text. It must match this JSON schema:\n" + schema.dump();
            if (in.messages.empty() || (in.messages[0].role != "system" && in.messages[0].role != "developer")) {
                common_chat_msg m; m.role = "system"; m.content = say;
                in.messages.insert(in.messages.begin(), m);
            } else if (!in.messages[0].content_parts.empty()) {
                common_chat_msg_content_part t; t.type = "text"; t.text = "\n\n" + say;
                in.messages[0].content_parts.push_back(t);
            } else in.messages[0].content += "\n\n" + say;
        }
        common_chat_params & cp = *p.cp;
        const auto not_listed = g9api::tools_not_listed(body);
        cp = g9api::apply_tools(tx.templates(), in, not_listed);
        auto pp = std::make_shared<common_chat_parser_params>(cp);
        pp->parser = cp.parser;
        // Print the template's preserved tokens into the reply, as llama-server does: Qwen4 has <think>, </think>,
        // <tool_call> and </tool_call> as control tokens, and without them the parser sees neither the end of the
        // reasoning nor the tool calls.
        for (auto & t : cp.preserved_tokens) { auto v = tx.tokenize(t, false, true); if (v.size() == 1) g.keep.push_back(v[0]); }
        std::sort(g.keep.begin(), g.keep.end());
        // G9_TOOL_GRAMMAR=0: sample tool calls unconstrained (as before)
        if (!ink_chat && need_call) {
            if (!cp.grammar_lazy || cp.grammar.empty()) throw std::runtime_error("tool_choice required: this template has no tool-call grammar");
            auto gp = std::make_shared<common_chat_params>(cp);
            gp->grammar_lazy = false;   // after any thinking (free, as with response_format) the call starts at once
            const std::string req = g9api::grammar_calls_required(gp->grammar);   // and cannot be left out
            if (!req.empty()) gp->grammar = req;
            else fprintf(stderr, "g9-server: tool_choice required: no optional tool-call-root rule in the tool-call grammar; it is used as written\n");
            g.grammar = gp;
        } else if (!ink_chat && cp.grammar_lazy && !cp.grammar.empty() && !(getenv("G9_TOOL_GRAMMAR") && atoi(getenv("G9_TOOL_GRAMMAR")) == 0)) g.grammar = p.cp;
        if (!schema.is_null()) {   // response_format: the answer (after any thinking) is JSON matching the schema
            // beside tools the reply is a tool call or the JSON answer (codex exec --output-schema sends both); a required call wins
            const bool beside = !in.tools.empty() && in.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;
            auto gp = std::make_shared<common_chat_params>();
            gp->grammar = json_schema_to_grammar(common_json::parse(schema.dump()));
            if (beside && need_call && !ink_chat) gp = nullptr;   // the grammar set above
            else if (beside && !ink_chat) {
                const std::string calls = g9api::grammar_calls_required(cp.grammar);
                if (calls.empty()) throw std::invalid_argument("response_format json_object / json_schema cannot be combined with tools on this model");
                gp->grammar = g9api::grammar_calls_or_answer(calls, gp->grammar);
                gp->grammar_lazy = false;
                gp->generation_prompt = cp.generation_prompt;
                gp->preserved_tokens = cp.preserved_tokens;
                gp->thinking_start_tag = cp.thinking_start_tag;
                gp->thinking_end_tags = cp.thinking_end_tags;
            } else if (ink_chat) {
                // Inkling's answer is a block <|content_text|>...<|end_message|> after its thinking blocks: a lazy grammar
                // from <|content_text|> (grammar literals match a control token's text) to <|end_message|>, then the end
                std::string & gm = gp->grammar;
                const size_t r0 = gm.compare(0, 9, "root ::= ") == 0 ? 0 : gm.find("\nroot ::= ");
                if (r0 == std::string::npos) throw std::runtime_error("internal: the schema grammar has no root rule");
                gm.replace(r0 == 0 ? 0 : r0 + 1, 4, "json-root");
                gm = "root ::= \"<|content_text|>\" json-root \"<|end_message|>\"\n" + gm;
                gp->grammar_lazy = true;
                common_grammar_trigger tr;
                tr.type = COMMON_GRAMMAR_TRIGGER_TYPE_WORD;
                tr.value = "<|content_text|>";
                gp->grammar_triggers.push_back(tr);
            } else {
                gp->grammar_lazy = false;
                gp->generation_prompt = cp.generation_prompt;   // the thinking the template opened stays free
                gp->thinking_start_tag = cp.thinking_start_tag;
                gp->thinking_end_tags = cp.thinking_end_tags;
            }
            if (gp) g.grammar = gp;
        }
        if (ink_chat && need_call) {
            // Inkling, tool_choice required: no text block (<|content_text|> is never sampled), and its tool block
            // <|content_invoke_tool_json|>{"name": ..., "args": ...}<|end_message|> follows one tool's schema
            json alts = json::array();
            for (const auto & t : in.tools) {
                json params = json::object();
                try { if (!t.parameters.empty()) params = json::parse(t.parameters); } catch (const std::exception &) {}
                if (!params.is_object() || params.empty()) params = {{"type", "object"}};
                alts.push_back({{"type", "object"}, {"properties", {{"name", {{"const", t.name}}}, {"args", params}}},
                                {"required", json::array({"name", "args"})}, {"additionalProperties", false}});
            }
            const json sch = alts.size() == 1 ? alts[0] : json{{"anyOf", alts}};
            auto gp = std::make_shared<common_chat_params>();
            gp->grammar = json_schema_to_grammar(common_json::parse(sch.dump()));
            std::string & gm = gp->grammar;
            const size_t r0 = gm.compare(0, 9, "root ::= ") == 0 ? 0 : gm.find("\nroot ::= ");
            if (r0 == std::string::npos) throw std::runtime_error("internal: the tool grammar has no root rule");
            gm.replace(r0 == 0 ? 0 : r0 + 1, 4, "json-root");
            gm = "root ::= \"<|content_invoke_tool_json|>\" json-root \"<|end_message|>\"\n" + gm;
            gp->grammar_lazy = true;
            common_grammar_trigger tr;
            tr.type = COMMON_GRAMMAR_TRIGGER_TYPE_WORD;
            tr.value = "<|content_invoke_tool_json|>";
            gp->grammar_triggers.push_back(tr);
            g.grammar = gp;
            // a text block, or a second thinking block (where the model would answer), opens a tool block instead
            auto one = [&](const char * t) { const auto v = tx.tokenize(t, false, true); return v.size() == 1 ? v[0] : -1; };
            g.ink_call = one("<|content_invoke_tool_json|>"); g.ink_text = one("<|content_text|>"); g.ink_think = one("<|content_thinking|>");
            if (g.ink_call < 0 || g.ink_text < 0 || g.ink_think < 0) throw std::runtime_error("internal: Inkling's block tokens not found");
        }
        if (body.value("logprobs", false)) {   // OpenAI: logprobs true, top_logprobs 0 .. 20
            const int n = body.value("top_logprobs", 0);
            if (n < 0 || n > 20) throw std::invalid_argument("top_logprobs must be 0 .. 20");
            g.logprobs = n;
        }
        if (images.empty()) {
            p.toks = tx.prompt_tokens(cp);
            if (sys_checkpoint && !ink_chat) g.sys_end = sys_boundary(in, not_listed, p.toks);
            // Only a long system prompt followed by a short first question. Reuse the existing snapshot
            // pool and retain the normal end checkpoint. Never split the image prefill itself.
            if (vision_prefix && rep.groups.size() <= 1 && think_set && !think && re.is_null() && schema.is_null() &&
                in.tools.empty() && in.messages.size() == 2 && in.messages[0].role == "system" &&
                in.messages[1].role == "user" && p.toks.size() >= 256) {
                const int cut = sys_boundary(in, not_listed, p.toks);
                if (cut > 0 && p.toks.size() - (size_t) cut <= 32) g.sys_end = cut;
            }
            // Dense Qwen templates omit the empty thinking block from older tool turns.
            // Keep the usual end checkpoint too. Only cut on an exact token suffix.
            if (tool_checkpoint && !g.sys_end && !think && !in.tools.empty() && p.toks.size() >= 256) {
                const auto suffix = tx.tokenize("<think>\n\n</think>\n\n", false, true);
                if (suffix.size() > 1 && suffix.size() < p.toks.size() &&
                    std::equal(suffix.rbegin(), suffix.rend(), p.toks.rbegin()))
                    g.tool_prefix = (int) (p.toks.size() - suffix.size());
            }
        }
        else {   // text tokens + image rows (encoded here, outside the engine thread)
            std::vector<VisionSeg> segs;
            const auto te = clk::now();
            int hits = 0;
            double encode_ms = 0;
            {
                std::lock_guard<std::mutex> lk(vis_mu);
                vis->video_budget = std::max(1, n_ctx - 1024);   // the videos' frames leave room for text and the reply
                segs = vis->segments(cp, images, eng.n_embd());
                for (auto & v : vis->videos) video_log(v);
                hits = vis->cache_hits;
                encode_ms = vis->encode_ms;
            }
            const double ems = std::chrono::duration<double, std::milli>(clk::now() - te).count();
            for (auto & s : segs) {
                if (!s.image) { p.toks.insert(p.toks.end(), s.toks.begin(), s.toks.end()); continue; }
                ImgSpan im;
                im.at = (int) p.toks.size(); im.nx = s.nx; im.ny = s.ny; im.seq = s.seq; im.id = s.id;
                uint64_t h = 1469598103934665603ull;   // FNV-1a of the image id (SHA-256 hex), then one id a row
                for (unsigned char c : s.id) { h ^= c; h *= 1099511628211ull; }
                // sequential spans: the row count joins the identity too (prefix reuse matches image id and rows)
                if (s.seq) for (int k = 0; k < 4; ++k) { h ^= (unsigned char) (s.nx >> (8 * k)); h *= 1099511628211ull; }
                for (int k = 0; k < s.nx * s.ny; ++k)
                    p.toks.push_back(-1 - (int32_t) (((h + (uint64_t) k * 0x9E3779B97F4A7C15ull) >> 33) & 0x3FFFFFFF));
                im.embd = std::make_shared<const std::vector<float>>(std::move(s.embd));
                g.imgs.push_back(im);
            }
            g.enc_hits = hits;
            fprintf(stderr, "g9-server: %zu image%s (%d from the encoder cache) in %.0f ms (%s encoder), %zu prompt tokens, encode %.1f ms\n",
                    images.size(), images.size() == 1 ? "" : "s", hits, ems, vis->encoder_backend(), p.toks.size(), encode_ms);
        }
        static const bool think_room = getenv("G9_THINK_ROOM") && atoi(getenv("G9_THINK_ROOM")) != 0;
        // 4B can spend the whole response on reasoning before its JSON grammar starts.
        // Keep explicit G9_THINK_ROOM=0 and all unstructured requests unchanged.
        const bool reserve_json = small_schema_room && !getenv("G9_THINK_ROOM") && !schema.is_null() && in.enable_thinking;
        if ((think_room || reserve_json) && !ink_chat) {
            auto one = [&](const std::string & t) { const auto v = tx.tokenize(t, false, true); return v.size() == 1 ? v[0] : -1; };
            budget_from(body, g);
            std::string ts = cp.thinking_start_tag.empty() ? "<think>" : cp.thinking_start_tag;
            std::string te = "</think>";
            for (const auto & tag : cp.thinking_end_tags) {
                if (tag != "[TOOL_CALLS]" && tag != "<tool_call>") { te = tag; break; }
            }
            if (one(te) < 0 && one("<channel|>") >= 0) { ts = "<|channel>"; te = "<channel|>"; }   // Gemma 4's
            g.think_start = one(ts); g.think_end = one(te);
            const size_t a = cp.generation_prompt.rfind(ts), b = cp.generation_prompt.rfind(te);
            g.think_open = a != std::string::npos && (b == std::string::npos || b < a);
        }
        p.stream = body.value("stream", false);
        sampler_from(body, g);
        for (auto & s : cp.additional_stops) g.stop.push_back(s);
        const bool ic = ink_chat;
        p.parse = [pp, ic, ink_tools](const std::string & text, bool partial) {
            if (ic) return Text::inkling_parse(text, ink_tools, partial);
            return parse_content_or_chat(text, partial, *pp);
        };
        // Inkling: where its last consumed <|end_message|> ends, so the final step never re-sends the delimiter
        if (ink_chat) p.consumed = [ink_tools](const std::string & text) { size_t e; Text::inkling_parse(text, ink_tools, false, &e); return e; };
        return p;
    };
    // a raw prompt (Ollama generate with raw): no template, the reply is plain text
    auto prepare_raw = [&](const std::string & prompt, const json & body) {
        Prep p;
        if (prompt.empty()) throw std::invalid_argument("prompt is empty");
        p.toks = tx.tokenize(prompt, true, false);
        p.stream = body.value("stream", false);
        sampler_from(body, p.g);
        if (!g9api::response_schema(body.contains("response_format") ? body["response_format"] : json()).is_null())
            throw std::invalid_argument("format is not supported with raw");
        p.parse = [](const std::string & text, bool) { common_chat_msg m; m.role = "assistant"; m.content = text; return m; };
        return p;
    };
    auto parse_body = [](const httplib::Request & rq, json & body) -> std::string {   // "" or what is wrong
        try { body = json::parse(rq.body); } catch (const std::exception & e) { return std::string("bad json: ") + e.what(); }
        return "";
    };
    // G9_CTX_400 (default 1): a prompt the context cannot hold is a 400 in each API's own words before anything is sent
    // (OpenAI context_length_exceeded, Anthropic "prompt is too long: N tokens > M maximum"), which clients read as
    // "compact the chat" and do not retry. 2.1.2 found it in the engine: a 500 (streams: a 200, then an error event),
    // which agents retry as a server fault. 0: as 2.1.2. The engine's own limit: the prompt and 8 tokens.
    static const bool ctx_400 = !getenv("G9_CTX_400") || atoi(getenv("G9_CTX_400")) != 0;
    // G9_CTX_ROOM=N (default 0: off): with G9_CTX_400, a prompt that leaves fewer than N tokens for the reply (or fewer
    // than its max_tokens, when that is smaller) gets the same 400. Without it a prompt that still fits by a few hundred
    // tokens is taken and its reply is cut by the context: near the end of a long chat an agent gets turn after turn
    // cut inside the thinking (`length`, no answer) until its prompt no longer fits at all. With it the agent compacts
    // its chat at once. N is held to half the context.
    static const int ctx_room = getenv("G9_CTX_ROOM") ? std::max(0, atoi(getenv("G9_CTX_ROOM"))) : 0;
    auto reply_room = [&](const Prep & p) { return std::max(8, std::min({ctx_room, (int) n_ctx / 2, (int) p.g.max_tokens})); };
    auto too_long = [&](const Prep & p) { return ctx_400 && (int) p.toks.size() + reply_room(p) > (int) n_ctx; };
    auto too_long_msg = [&](const Prep & p) {
        fprintf(stderr, "g9-server: prompt of %zu tokens refused: the context holds %d and a reply needs %d of them (400)\n", p.toks.size(),
                (int) n_ctx, reply_room(p));
        return "This model's maximum context length is " + std::to_string(n_ctx) + " tokens, and a reply needs at least " + std::to_string(reply_room(p)) +
               " of them. However, your messages resulted in " +
               std::to_string(p.toks.size()) + " tokens. Please reduce the length of the messages.";
    };
    auto oai_too_long = [&](httplib::Response & res, const Prep & p, const char * param = "messages") {
        res.status = 400;
        res.set_content(json{{"error", {{"message", too_long_msg(p)}, {"type", "invalid_request_error"}, {"param", param},
                                        {"code", "context_length_exceeded"}, {"n_prompt_tokens", (int) p.toks.size()}, {"n_ctx", n_ctx}}}}.dump(),
                        "application/json");
    };

    // ======================================================== OpenAI: POST /v1/chat/completions
    svr.Post("/v1/chat/completions", [&](const httplib::Request & rq, httplib::Response & res) {
        json body;
        if (auto e = parse_body(rq, body); !e.empty()) { oai_err(res, 400, e); return; }
        Prep p;
        const auto gone = std::make_shared<std::atomic<bool>>(false);
        try { const auto watch = watch_client(rq, gone); g9api::check_chat_options(body); p = prepare(body, gone); }
        catch (const ReadGone &) { client_left(res); return; }
        catch (const std::exception & e) { oai_err(res, 400, e.what()); return; }
        if (too_long(p)) { oai_too_long(res, p); return; }
        const std::string id = rand_id("chatcmpl-");
        const int64_t created = time(nullptr);
        auto usage = [](const GenOut & o) {
            return json{{"prompt_tokens", o.n_prompt}, {"completion_tokens", o.n_gen}, {"total_tokens", o.n_prompt + o.n_gen}};
        };
        auto timings = [mtp_d](const GenOut & o) {
            json t = {{"prompt_n", o.n_prompt - o.n_reused}, {"cache_n", o.n_reused}, {"prompt_ms", o.t_prompt * 1e3},
                      {"predicted_n", o.n_gen}, {"predicted_ms", o.t_gen * 1e3}, {"predicted_per_second", o.t_gen > 0 ? o.n_gen / o.t_gen : 0.0}};
            if (o.cycles) {
                t["draft_accepted_per_cycle"] = (double) o.accepted / o.cycles;
                json d = {{"max_depth", mtp_d}, {"gap", mtp_gap}, {"vocab", draft_vocab}};   // vocab 0: full, or chosen each cycle
                static const char * const who[] = {"mtp", "lookup", "dflash"};
                for (int k = 0; k < 3; ++k)
                    if (o.by[k].cycles) d[who[k]] = {{"cycles", o.by[k].cycles}, {"drafted", o.by[k].tokens}, {"accepted", o.by[k].kept}};
                t["draft"] = d;
            }
            if (o.img_rows) { t["image_rows"] = o.img_rows; t["image_rows_reused"] = o.img_rows_reused; t["image_encoder_cache_hits"] = o.enc_hits; }
            return t;
        };
        // logprobs (asked for): every generated token, reasoning and tool-call tokens included, as OpenAI's content list
        const bool want_lp = p.g.logprobs >= 0;
        auto lp_json = [&tx](const GenOut & o) {
            auto one = [&tx](int32_t id, float lp) {
                const std::string t = tx.piece(id, true);
                json b = json::array();
                for (unsigned char c : t) b.push_back((int) c);
                // a token can hold part of a UTF-8 character: the text gets U+FFFD there, bytes has the exact bytes
                const std::string tt = json::parse(json(t).dump(-1, ' ', false, json::error_handler_t::replace)).get<std::string>();
                return json{{"token", tt}, {"logprob", lp}, {"bytes", b}};
            };
            json c = json::array();
            for (const TokLogprob & x : o.lps) {
                json e = one(x.id, x.lp), top = json::array();
                for (auto & a : x.top) top.push_back(one(a.first, a.second));
                e["top_logprobs"] = top;
                c.push_back(e);
            }
            return json{{"content", c}};
        };
        p.g.gone = gone;
        p.g.session = session_key(rq);
        if (!p.stream) {
            Reply r;
            try { r = run_whole(eng, p, &rq); } catch (const std::exception & e) { oai_err(res, 500, e.what(), "server_error"); return; }
            const std::string fin = !r.msg.tool_calls.empty() ? "tool_calls" : r.o.finish;
            json ch = {{"index", 0}, {"message", oai_message(r.msg)}, {"finish_reason", fin}};
            if (want_lp) ch["logprobs"] = lp_json(r.o);
            json j = {{"id", id}, {"object", "chat.completion"}, {"created", created}, {"model", alias},
                      {"choices", json::array({ch})},
                      {"usage", usage(r.o)}, {"timings", timings(r.o)}};
            res.set_content(j.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
            return;
        }
        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider("text/event-stream", [&eng, p, id, created, alias, usage, timings, want_lp, lp_json](size_t, httplib::DataSink & sink) {
            // G9_SSE_PING: seconds of silence before a keep-alive comment (default 15, 0 off)
            const int ping = getenv("G9_SSE_PING") ? atoi(getenv("G9_SSE_PING")) : 15;
            KeepAlive ka([&sink](const char * b, size_t n) { return sink.write(b, n); }, std::chrono::seconds(ping), ":\n\n", p.g.gone, [&sink]() { return sink.is_writable(); });
            auto send = [&](const json & j) { return ka.write("data: " + j.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n"); };
            auto chunk = [&](const json & delta, const json & fin) {
                return json{{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", alias},
                            {"choices", json::array({json{{"index", 0}, {"delta", delta}, {"finish_reason", fin}}})}};
            };
            send(chunk(json{{"role", "assistant"}, {"content", nullptr}}, nullptr));
            StreamGuard guard;
            bool any_tool = false;
            GenOut o;
            try {
                o = run_streamed(eng, p, guard, [&](const common_chat_msg_diff & d) {
                    json delta = json::object();
                    if (!d.reasoning_content_delta.empty()) delta["reasoning_content"] = d.reasoning_content_delta;
                    if (!d.content_delta.empty()) delta["content"] = d.content_delta;
                    if (d.tool_call_index != std::string::npos) {
                        any_tool = true;
                        json tc = {{"index", d.tool_call_index}};
                        if (!d.tool_call_delta.id.empty() || !d.tool_call_delta.name.empty()) {   // a call's first delta: its id
                            tc["id"] = d.tool_call_delta.id.empty() ? rand_id("call_") : d.tool_call_delta.id; tc["type"] = "function";
                        }
                        json fn = json::object();
                        if (!d.tool_call_delta.name.empty()) fn["name"] = d.tool_call_delta.name;
                        fn["arguments"] = d.tool_call_delta.arguments;
                        tc["function"] = fn;
                        delta["tool_calls"] = json::array({tc});
                    }
                    return delta.empty() || send(chunk(delta, nullptr));
                });
            } catch (const std::exception & e) {
                send(json{{"error", {{"message", e.what()}, {"type", "server_error"}, {"code", 500}}}}); ka.stop(); sink.done(); return false;
            }
            if (o.finish == "stop" && guard.unfinished_call()) {
                fprintf(stderr, "g9-server: the model's tool call cannot be read to its end: stream ended with an error\n");
                send(json{{"error", {{"message", "server error: the model wrote a tool call that cannot be read to its end; do not run it, retry the request"},
                                     {"type", "server_error"}, {"code", 500}}}});
                ka.write("data: [DONE]\n\n");
                ka.stop();
                sink.done();
                return true;
            }
            if (want_lp) {   // the token log-probabilities in one chunk at the end (the deltas are parsed text, not tokens)
                json c = chunk(json::object(), nullptr);
                c["choices"][0]["logprobs"] = lp_json(o);
                send(c);
            }
            json last = chunk(json::object(), any_tool && !cut_in_call(guard, o.finish) ? std::string("tool_calls") : o.finish);
            last["usage"] = usage(o); last["timings"] = timings(o);
            send(last);
            ka.write("data: [DONE]\n\n");
            ka.stop();
            sink.done();
            return true;
        });
    });

    // ======================================================== OpenAI: POST /v1/responses, /v1/responses/input_tokens
    // stateless (g9api::responses_to_oai): the conversation comes whole in `input`, and nothing is stored
    svr.Post("/v1/responses/input_tokens", [&](const httplib::Request & rq, httplib::Response & res) {
        json body;
        if (auto e = parse_body(rq, body); !e.empty()) { oai_err(res, 400, e); return; }
        const auto gone = std::make_shared<std::atomic<bool>>(false);
        try {
            const auto watch = watch_client(rq, gone);
            const int n = (int) prepare(g9api::responses_to_oai(body), gone).toks.size();
            res.set_content(json{{"object", "response.input_tokens"}, {"input_tokens", n}}.dump(), "application/json");
        } catch (const ReadGone &) { client_left(res); }
        catch (const std::exception & e) { oai_err(res, 400, e.what()); }
    });
    svr.Post("/v1/responses", [&](const httplib::Request & rq, httplib::Response & res) {
        json body, names;   // names: the tools that are not plain functions
        if (auto e = parse_body(rq, body); !e.empty()) { oai_err(res, 400, e); return; }
        Prep p;
        const auto gone = std::make_shared<std::atomic<bool>>(false);
        try { const auto watch = watch_client(rq, gone); p = prepare(g9api::responses_to_oai(body, &names), gone); }
        catch (const ReadGone &) { client_left(res); return; }
        catch (const std::exception & e) { oai_err(res, 400, e.what()); return; }
        if (too_long(p)) { oai_too_long(res, p, "input"); return; }
        const json base = g9api::resp_object(body, rand_id("resp_"), body.contains("model") && body["model"].is_string() ? body["model"].get<std::string>() : alias);
        auto usage = [](const GenOut & o) { return g9api::resp_usage(o.n_prompt, o.n_reused, o.n_gen); };
        p.g.gone = gone;
        p.g.session = session_key(rq);
        if (!p.stream) {
            Reply r;
            try { r = run_whole(eng, p, &rq); } catch (const std::exception & e) { oai_err(res, 500, e.what(), "server_error"); return; }
            const json j = g9api::resp_whole(base, names, rand_id, oai_message(r.msg), r.o.finish, usage(r.o));
            res.set_content(j.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
            return;
        }
        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider("text/event-stream", [&eng, p, base, names, usage](size_t, httplib::DataSink & sink) {
            const int ping = getenv("G9_SSE_PING") ? atoi(getenv("G9_SSE_PING")) : 15;
            KeepAlive ka([&sink](const char * b, size_t n) { return sink.write(b, n); }, std::chrono::seconds(ping), resp_keepalive(), p.g.gone,
                         [&sink] { return sink.is_writable(); });
            g9api::RespItems items;
            items.send = [&ka](const char * ev, const json & j) { return ka.write(sse_event(ev, j.dump(-1, ' ', false, json::error_handler_t::replace))); };
            items.new_id = rand_id;
            items.names = names;
            items.start(base);
            StreamGuard guard;
            bool ok = true;
            try {
                const GenOut o = run_streamed(eng, p, guard, [&](const common_chat_msg_diff & d) { return items.feed(d); });
                items.end(base, o.finish, guard.unfinished_call(), usage(o));
            } catch (const std::exception & e) { items.fail(base, e.what()); ok = false; }
            ka.stop();
            sink.done();
            return ok;
        });
    });

    // ======================================================== /tokenize, /detokenize (llama-server's shapes)
    svr.Post("/tokenize", [&](const httplib::Request & rq, httplib::Response & res) {
        json body;
        if (auto e = parse_body(rq, body); !e.empty()) { oai_err(res, 400, e); return; }
        try {
            if (!body.is_object() || !body.contains("content") || !body["content"].is_string()) throw std::invalid_argument("content (a string) is required");
            const auto t = tx.tokenize(body["content"].get<std::string>(), body.value("add_special", false), body.value("parse_special", true));
            json out = json::array();
            if (body.value("with_pieces", false)) for (int32_t x : t) out.push_back(json{{"id", x}, {"piece", tx.piece(x, true)}});
            else for (int32_t x : t) out.push_back(x);
            res.set_content(json{{"tokens", out}}.dump(), "application/json");
        } catch (const std::exception & e) { oai_err(res, 400, e.what()); }
    });
    svr.Post("/detokenize", [&](const httplib::Request & rq, httplib::Response & res) {
        json body;
        if (auto e = parse_body(rq, body); !e.empty()) { oai_err(res, 400, e); return; }
        try {
            if (!body.is_object() || !body.contains("tokens") || !body["tokens"].is_array()) throw std::invalid_argument("tokens (a list of token ids) is required");
            std::string s;
            const int nv = tx.n_vocab();
            for (auto & x : body["tokens"]) {
                if (!x.is_number_integer() || x.get<int64_t>() < 0 || x.get<int64_t>() >= nv) throw std::invalid_argument("tokens: not a token id: " + x.dump());
                s += tx.piece(x.get<int32_t>(), body.value("special", true));
            }
            res.set_content(json{{"content", s}}.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        } catch (const std::exception & e) { oai_err(res, 400, e.what()); }
    });

    // ======================================================== Ollama: /api/chat, /api/generate, /api/tags, /api/show, /api/ps, /api/version
    auto ollama_details = [&]() {
        return json{{"parent_model", ""}, {"format", "gguf"}, {"family", arch_name}, {"families", json::array({arch_name})},
                    {"parameter_size", ""}, {"quantization_level", ""}};
    };
    auto ollama_stats = [](json & j, const GenOut & o) {   // durations in nanoseconds
        j["total_duration"] = (int64_t) ((o.t_prompt + o.t_gen) * 1e9);
        j["load_duration"] = 0;
        j["prompt_eval_count"] = o.n_prompt;
        j["prompt_eval_duration"] = (int64_t) (o.t_prompt * 1e9);
        j["eval_count"] = o.n_gen;
        j["eval_duration"] = (int64_t) (o.t_gen * 1e9);
    };
    auto ollama_run = [&](const httplib::Request & rq, httplib::Response & res, bool gen) {
        json body;
        if (auto e = parse_body(rq, body); !e.empty()) { ollama_err(res, 400, e); return; }
        const std::string model = body.is_object() && body.contains("model") && body["model"].is_string() && !body["model"].get<std::string>().empty()
                                ? body["model"].get<std::string>() : alias;
        Prep p;
        const auto gone = std::make_shared<std::atomic<bool>>(false);
        try {
            const auto watch = watch_client(rq, gone);
            if (gen) {
                g9api::drop_nulls(body);
                const bool has_img = body.is_object() && body.contains("images") && body["images"].is_array() && !body["images"].empty();
                if (body.is_object() && !has_img && (!body.contains("prompt") || (body["prompt"].is_string() && body["prompt"].get<std::string>().empty()))) {
                    // no prompt: Ollama loads the model (it is loaded) and answers done
                    res.set_content(json{{"model", model}, {"created_at", g9api::rfc3339_now()}, {"response", ""}, {"done", true}, {"done_reason", "load"}}.dump(),
                                    "application/json");
                    return;
                }
                const json o = g9api::ollama_generate_to_oai(body);
                if (body.value("raw", false)) {
                    if (has_img) throw std::invalid_argument("images are not supported with raw");
                    p = prepare_raw(body.value("prompt", std::string()), o);
                } else p = prepare(o, gone);
            } else p = prepare(g9api::ollama_chat_to_oai(body), gone);
        } catch (const ReadGone &) { client_left(res); return; }
        catch (const std::exception & e) { ollama_err(res, 400, e.what()); return; }
        if (too_long(p)) { ollama_err(res, 400, too_long_msg(p)); return; }
        p.g.gone = gone;
        p.g.session = session_key(rq);
        if (!p.stream) {
            Reply r;
            try { r = run_whole(eng, p, &rq); } catch (const std::exception & e) { ollama_err(res, 500, e.what()); return; }
            json j = {{"model", model}, {"created_at", g9api::rfc3339_now()}};
            if (gen) {
                j["response"] = r.msg.content;
                if (!r.msg.reasoning_content.empty()) j["thinking"] = r.msg.reasoning_content;
            } else {
                json m = {{"role", "assistant"}, {"content", r.msg.content}};
                if (!r.msg.reasoning_content.empty()) m["thinking"] = r.msg.reasoning_content;
                if (!r.msg.tool_calls.empty()) {
                    try { m["tool_calls"] = g9api::ollama_tool_calls(oai_message(r.msg)["tool_calls"]); }
                    catch (const std::exception &) { m["content"] = r.o.text; }   // arguments not a JSON object: the text it was
                }
                j["message"] = m;
            }
            j["done"] = true;
            j["done_reason"] = g9api::ollama_done_reason(r.o.finish);
            ollama_stats(j, r.o);
            res.set_content(j.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
            return;
        }
        // NDJSON: one object a line. No keep-alive lines (NDJSON has no comment line; Ollama sends none either).
        res.set_chunked_content_provider("application/x-ndjson", [&eng, p, model, gen, ollama_stats](size_t, httplib::DataSink & sink) {
            auto line = [&](const json & j) { const std::string s = j.dump(-1, ' ', false, json::error_handler_t::replace) + "\n"; return sink.write(s.data(), s.size()); };
            auto part = [&](const std::string & content, const std::string & thinking) {
                json j = {{"model", model}, {"created_at", g9api::rfc3339_now()}};
                if (gen) { j["response"] = content; if (!thinking.empty()) j["thinking"] = thinking; }
                else { json m = {{"role", "assistant"}, {"content", content}}; if (!thinking.empty()) m["thinking"] = thinking; j["message"] = m; }
                j["done"] = false;
                return j;
            };
            StreamGuard guard;
            GenOut o;
            try {
                o = run_streamed(eng, p, guard, [&](const common_chat_msg_diff & d) {
                    if (!d.reasoning_content_delta.empty() && !line(part("", d.reasoning_content_delta))) return false;
                    if (!d.content_delta.empty() && !line(part(d.content_delta, ""))) return false;
                    return true;   // tool calls go out whole at the end (Ollama sends a call in one piece)
                });
            } catch (const std::exception & e) { line(json{{"error", e.what()}}); sink.done(); return false; }
            if (o.finish == "stop" && guard.unfinished_call()) {
                line(json{{"error", "server error: the model wrote a tool call that cannot be read to its end; do not run it, retry the request"}});
                sink.done();
                return true;
            }
            if (!gen && !guard.prev.tool_calls.empty() && !cut_in_call(guard, o.finish)) {
                json j = part("", "");
                try { j["message"]["tool_calls"] = g9api::ollama_tool_calls(oai_message(guard.prev)["tool_calls"]); line(j); }
                catch (const std::exception &) { line(json{{"error", "server error: the model wrote tool call arguments that are not a JSON object"}}); sink.done(); return true; }
            }
            json last = part("", "");
            last["done"] = true;
            last["done_reason"] = g9api::ollama_done_reason(o.finish);
            ollama_stats(last, o);
            line(last);
            sink.done();
            return true;
        });
    };
    svr.Post("/api/chat", [&](const httplib::Request & rq, httplib::Response & res) { ollama_run(rq, res, false); });
    svr.Post("/api/generate", [&](const httplib::Request & rq, httplib::Response & res) { ollama_run(rq, res, true); });
    svr.Get("/api/version", [](const httplib::Request &, httplib::Response & res) {
        res.set_content("{\"version\":\"0.13.0\"}", "application/json");   // an Ollama version clients accept
    });
    auto ollama_model = [&]() {
        return json{{"name", alias}, {"model", alias}, {"modified_at", g9api::rfc3339_now()}, {"size", model_bytes}, {"digest", digest},
                    {"details", ollama_details()}};
    };
    svr.Get("/api/tags", [&](const httplib::Request &, httplib::Response & res) {
        res.set_content(json{{"models", json::array({ollama_model()})}}.dump(), "application/json");
    });
    svr.Get("/api/ps", [&](const httplib::Request &, httplib::Response & res) {
        json m = ollama_model();
        m.erase("modified_at");
        size_t fr = 0, tot = 0;
        m["expires_at"] = "2999-01-01T00:00:00Z";   // never unloaded
        m["size_vram"] = hipMemGetInfo(&fr, &tot) == hipSuccess ? (int64_t) (tot - fr) : model_bytes;
        m["context_length"] = n_ctx;
        res.set_content(json{{"models", json::array({m})}}.dump(), "application/json");
    });
    svr.Post("/api/show", [&](const httplib::Request & rq, httplib::Response & res) {
        json body;
        if (auto e = parse_body(rq, body); !e.empty()) { ollama_err(res, 400, e); return; }
        json caps = json::array({"completion", "tools", "thinking"});
        if (vis || gvis) caps.push_back("vision");
        json j = {{"modelfile", ""}, {"parameters", ""}, {"template", ""}, {"details", ollama_details()},
                  {"model_info", {{"general.architecture", arch_name}, {arch_name + ".context_length", n_ctx}}},
                  {"capabilities", caps}, {"modified_at", g9api::rfc3339_now()}};
        res.set_content(j.dump(), "application/json");
    });
    for (const char * pth : {"/api/pull", "/api/push", "/api/create", "/api/copy", "/api/embed", "/api/embeddings"})
        svr.Post(pth, [&](const httplib::Request & rq, httplib::Response & res) { ollama_err(res, 501, rq.path + " is not supported by Ruby's server"); });
    svr.Delete("/api/delete", [&](const httplib::Request &, httplib::Response & res) { ollama_err(res, 501, "/api/delete is not supported by Ruby's server"); });

    // ======================================================== Anthropic: POST /v1/messages, /v1/messages/count_tokens
    svr.Post("/v1/messages/count_tokens", [&](const httplib::Request & rq, httplib::Response & res) {
        json body;
        if (auto e = parse_body(rq, body); !e.empty()) { anth_err(res, 400, e); return; }
        try {
            json o = g9api::anthropic_to_oai(body, false);
            o.erase("stream");
            res.set_content(json{{"input_tokens", (int) prepare(o).toks.size()}}.dump(), "application/json");
        } catch (const std::exception & e) { anth_err(res, 400, e.what()); }
    });
    svr.Post("/v1/messages", [&](const httplib::Request & rq, httplib::Response & res) {
        json body;
        if (auto e = parse_body(rq, body); !e.empty()) { anth_err(res, 400, e); return; }
        Prep p;
        std::vector<std::string> user_stops;
        const auto gone = std::make_shared<std::atomic<bool>>(false);
        try {
            const auto watch = watch_client(rq, gone);
            const json o = g9api::anthropic_to_oai(body);
            if (o.contains("stop")) for (auto & s : o["stop"]) user_stops.push_back(s.get<std::string>());
            p = prepare(o, gone);
        } catch (const ReadGone &) { client_left(res); return; }
        catch (const std::exception & e) { anth_err(res, 400, e.what()); return; }
        // G9_CTX_ROOM > 0 overrides reply room on all routes; when unset/0, /v1/messages still reserves min(max_tokens, 20000, n_ctx/4)
        // via g9api::anth_prompt_too_long so Claude Code's compaction summary fits in what the reported maximum leaves.
        if (ctx_room > 0) {
            if (too_long(p)) {
                too_long_msg(p);   // the log line
                anth_err(res, 400, "prompt is too long: " + std::to_string(p.toks.size()) + " tokens > " + std::to_string((int) n_ctx - reply_room(p)) + " maximum");
                return;
            }
        } else if (ctx_400) if (const std::string m = g9api::anth_prompt_too_long((int) p.toks.size(), n_ctx, p.g.max_tokens); !m.empty()) {
            fprintf(stderr, "g9-server: /v1/messages prompt of %zu tokens refused: %s (context %d, max_tokens %d) (400)\n", p.toks.size(), m.c_str(), n_ctx, p.g.max_tokens);
            anth_err(res, 400, m);
            return;
        }
        const std::string id = rand_id("msg_");
        const std::string model = body.is_object() && body.contains("model") && body["model"].is_string() ? body["model"].get<std::string>() : alias;
        auto usage = [](const GenOut & o) {   // input_tokens counts the prompt tokens processed; the reused prefix is a cache read
            return json{{"input_tokens", o.n_prompt - o.n_reused}, {"cache_creation_input_tokens", 0}, {"cache_read_input_tokens", o.n_reused},
                        {"output_tokens", o.n_gen}};
        };
        auto stop_seq = [user_stops](const GenOut & o) -> std::string {
            for (auto & s : user_stops) if (s == o.stop_word) return s;
            return "";
        };
        p.g.gone = gone;
        p.g.session = session_key(rq);
        if (!p.stream) {
            Reply r;
            try { r = run_whole(eng, p, &rq); } catch (const std::exception & e) { anth_err(res, 500, e.what(), "api_error"); return; }
            json content;
            try { content = g9api::anth_content(oai_message(r.msg)); }
            catch (const std::exception &) { common_chat_msg m = r.msg; m.tool_calls.clear(); m.content = r.o.text; content = g9api::anth_content(oai_message(m)); }
            bool tool = false;
            for (auto & c : content) if (c["type"] == "tool_use") tool = true;
            const std::string ss = stop_seq(r.o);
            json j = {{"id", id}, {"type", "message"}, {"role", "assistant"}, {"model", model}, {"content", content},
                      {"stop_reason", g9api::anth_stop_reason(tool, r.o.finish, ss)}, {"stop_sequence", ss.empty() ? json() : json(ss)},
                      {"usage", usage(r.o)}};
            res.set_content(j.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
            return;
        }
        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider("text/event-stream", [&eng, p, id, model, usage, stop_seq](size_t, httplib::DataSink & sink) {
            const int ping = getenv("G9_SSE_PING") ? atoi(getenv("G9_SSE_PING")) : 15;
            KeepAlive ka([&sink](const char * b, size_t n) { return sink.write(b, n); }, std::chrono::seconds(ping),
                         "event: ping\ndata: {\"type\": \"ping\"}\n\n", p.g.gone, [&sink] { return sink.is_writable(); });
            auto send = [&](const char * ev, const json & j) { return ka.write(std::string("event: ") + ev + "\ndata: " + j.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n"); };
            send("message_start", json{{"type", "message_start"},
                                       {"message", {{"id", id}, {"type", "message"}, {"role", "assistant"}, {"model", model}, {"content", json::array()},
                                                    {"stop_reason", nullptr}, {"stop_sequence", nullptr},
                                                    {"usage", {{"input_tokens", (int) p.toks.size()}, {"output_tokens", 0}}}}}});
            g9api::AnthBlocks blocks;
            blocks.send = send;
            blocks.new_id = [] { return rand_id("toolu_"); };
            StreamGuard guard;
            GenOut o;
            auto fail = [&](const std::string & msg) {
                blocks.close();
                send("error", g9api::anth_error("api_error", msg));
                ka.stop();
                sink.done();
            };
            try { o = run_streamed(eng, p, guard, [&](const common_chat_msg_diff & d) { return blocks.feed(d); }); }
            catch (const std::exception & e) { fail(e.what()); return false; }
            if (o.finish == "stop" && guard.unfinished_call()) {
                fail("server error: the model wrote a tool call that cannot be read to its end; do not run it, retry the request");
                return true;
            }
            blocks.close();
            const std::string ss = stop_seq(o);
            send("message_delta", json{{"type", "message_delta"},
                                       {"delta", {{"stop_reason", g9api::anth_stop_reason(blocks.any_tool && !cut_in_call(guard, o.finish), o.finish, ss)}, {"stop_sequence", ss.empty() ? json() : json(ss)}}},
                                       {"usage", usage(o)}});
            send("message_stop", json{{"type", "message_stop"}});
            ka.stop();
            sink.done();
            return true;
        });
    });
    fprintf(stderr, "g9-server: %s on http://%s:%d (ctx %d a slot, %d slots, mtp %d)\n", alias.c_str(), host.c_str(), port, n_ctx, eng.n_slots(), mtp_d);
    if (rep.multi()) {
        std::string l;
        for (size_t i = 0; i < rep.groups.size(); ++i) l += (i ? "; " : "") + std::to_string(i) + " on " + card_list(rep.groups[i]);
        fprintf(stderr, "g9-server: %zu replicas, a request runs on one of them: %s\n", rep.groups.size(), l.c_str());
    }
    // httplib sets SO_REUSEPORT only (Linux): a restart could not bind over the last server's TIME_WAIT connections,
    // and two servers could share one port. SO_REUSEADDR: rebind after a restart, a live listener still blocks it.
    svr.set_socket_options([](auto s) { int one = 1; setsockopt(s, SOL_SOCKET, SO_REUSEADDR, (const char *) &one, sizeof one); });
    g9guard::serving = true;
    // The router sends SIGTERM on eviction. Let httplib drain and destroy
    // the staged model normally instead of exiting with live GPU mappings.
    if (staged_nemo) {
        std::atomic<bool> done{false};
        std::thread shutdown([&] {
            while (!done.load()) {
                if (stopping.load() && svr.is_running()) { svr.stop(); break; }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        });
        const bool ok = svr.listen(host, port);
        done.store(true);
        shutdown.join();
        if (!ok) fprintf(stderr, "g9-server: cannot listen on %s:%d\n", host.c_str(), port);
        return ok ? 0 : 1;
    }
    if (!svr.listen(host, port)) { fprintf(stderr, "g9-server: cannot listen on %s:%d\n", host.c_str(), port); return 1; }
    return 0;
}
