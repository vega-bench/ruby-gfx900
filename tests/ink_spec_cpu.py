"""Inkling's copied drafts (G9_INK_SPEC) on the CPU, without a model or a card: g9-server's reply loop, verify_seq, verify_keep and the
conv kernels are taken from the sources as they are and run on a small made-up model, next to one token a step. The text, the finish
and the state (convs, position, tokens held) must be the same, and no picture's placeholder id (negative) may reach the model."""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ink = (ROOT / "src/models/inkling-2-mini/inkling.hip").read_text()
srv = (ROOT / "tools/g9-server.cpp").read_text()


def body(text, start):
    """The text from `start` to the end of the first { } block after it."""
    a = text.index(start)
    while text.find(";", a) < text.index("{", a):   # a declaration
        a = text.index(start, a + 1)
    i = text.index("{", a)
    n = 0
    for j in range(i, len(text)):
        n += {"{": 1, "}": -1}.get(text[j], 0)
        if n == 0:
            return text[a:j + 1]
    raise SystemExit("no end: " + start)


LAUNCH = re.compile(r"(\w+)<<<(dim3\([^;]*?\)|nb\([\w.]+\)|1), 256, 0, st_>>>\(")


def host(code):   # kernel<<<grid, 256, 0, st_>>>(args) -> LAUNCH(kernel, grid, args)
    return LAUNCH.sub(lambda m: "launch(%s, dim3(%s), " % (m[1], m[2]) if not m[2].startswith("dim3") else "launch(%s, %s, " % (m[1], m[2]), code)


kernels = "\n".join(body(ink, s) for s in ("__device__ __forceinline__ float conv1(", "__global__ void k_conv(", "__device__ __forceinline__ float conv1r(",
                                           "__global__ void k_conv_n(", "__global__ void k_conv_shift("))
methods = "\n".join(host(body(ink, s)) for s in ("const float * Inkling::verify_seq(", "void Inkling::seq_note(", "void Inkling::verify_keep("))
at = srv.index("INK_SPEC_DEFAULT), o.n_ubatch")
at = srv.index("const bool spec = is_.dmax > 0", at)
loop = body(srv[at:], "if (spec) {").replace("if (drafts > 0) fprintf(", "if (0) fprintf(")   # not a line a reply

CPP = r'''
#include "flint_spec.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace g9;
using clk = std::chrono::steady_clock;
#define __global__ static
#define __device__ static
#define __forceinline__ inline
#define __restrict__
#define G9_CK(x) (void) (x)
struct dim3 { int x, y; dim3(int a, int b = 1) : x(a), y(b) {} };
static dim3 blockIdx(0), threadIdx(0);
struct DStepSlot { int tok, pos, seq, kv; };
template <class F, class... A> void launch(F f, dim3 g, A... a) {
    for (int y = 0; y < g.y; ++y) for (int x = 0; x < g.x; ++x) for (int t = 0; t < 256; ++t) { blockIdx = dim3(x, y); threadIdx = dim3(t); f(a...); }
}
static int nb(int c) { return (c + 255) / 256; }
enum { hipMemcpyDeviceToDevice };
static int hipMemcpyAsync(void * d, const void * s, size_t n, int, int) { std::memcpy(d, s, n); return 0; }
@KERNELS@
struct DevBuf {
    void * p = nullptr; size_t n = 0; std::vector<float> v;
    void alloc(size_t b) { v.assign(b / 4 + 1, NAN); p = v.data(); n = b; }
    template <class T> T * as() { return (T *) p; }
};
constexpr int E = 288, CK = 300, VOCAB = 40, VISITS = 3;   // more than one block of 256 a conv
static int bad_id = 0;
static uint8_t emb_table[1];
static void k_embed_q8(const uint8_t *, int64_t, const int * st, float * out, int e) {
    if (blockIdx.x || threadIdx.x) return;
    if (*st < 0 || *st >= VOCAB) { ++bad_id; for (int i = 0; i < e; ++i) out[i] = 0; return; }
    for (int i = 0; i < e; ++i) out[i] = std::sin(0.37f * (float) (*st + 1) * (float) (i % 17 + 1));
}
static size_t ggml_row_size(int, int64_t) { return 0; }
struct Step {
    int t_[8];
    void set_n(int, int T, const int * toks, const int *, const int *) { std::copy(toks, toks + T, t_); }
    int * tok(int t) { return t_ + t; }
};
struct InklingConfig { int n_embd = E; };
struct Inkling {
    InklingConfig c_;
    struct { int n_verify = 8, n_ctx = 100000; } o_;
    struct Emb { int type = 0; int64_t ne[2] = {E, VOCAB}; } emb_s, * emb_ = &emb_s;
    struct { void * p = emb_table; } emb_dev_;
    struct Visit { DevBuf conv; };
    std::vector<Visit> vis_{VISITS};
    std::vector<int> npast_{0};
    size_t convn_ = 3 * (2 * CK + 2 * E);
    int slot_ = 0, n_past_ = 0, T_ = 64, C_ = 8, st_ = 0, nt_ = 1, vt_ = 0;
    bool chain_ = true, bat_ = false, seq_ = false, asplit_ = false, dsl_ = false, all_ = false;
    DevBuf cbak_, chist_, stg_, logit_;
    struct SeqConv { size_t off; float * st; int C; };
    std::vector<SeqConv> sconv_;
    size_t chist_n_ = 0;
    Step step_;
    std::vector<float> w;
    long steps = 0;
    Inkling() {
        std::mt19937 g(7);
        std::uniform_real_distribution<float> u(-0.4f, 0.4f);
        w.resize(4 * 512); for (float & x : w) x = u(g);
        stg_.alloc(8 * E * 4 + 64); logit_.alloc(8 * VOCAB * 4);
        for (auto & v : vis_) { v.conv.alloc(convn_ * 4); std::fill(v.conv.v.begin(), v.conv.v.end(), 0.f); }
    }
    void flush() {}
    // a step of T rows: four convs a visit, in order, then logits that follow the state
    void run(const float * rows, int T, bool) {
        nt_ = T; ++steps;
        std::vector<float> x(rows, rows + (size_t) T * E), k((size_t) T * CK), y((size_t) T * CK), o((size_t) T * E);
        for (auto & v : vis_) {
            float * cs = v.conv.as<float>() + slot_ * convn_;
            for (int part = 0; part < 4; ++part) {
                const int C = part < 2 ? CK : E;
                float * st = cs + (part < 2 ? (size_t) part * 3 * CK : (size_t) 6 * CK + (size_t) (part - 2) * 3 * E);
                if (part < 2) for (int t = 0; t < T; ++t) for (int c = 0; c < C; ++c) k[(size_t) t * C + c] = std::tanh(x[(size_t) t * E + (c * 7 + part) % E]);
                const float * in = part < 2 ? k.data() : x.data(); float * out = part < 2 ? y.data() : o.data();
                if (T == 1) launch(k_conv, dim3(nb(C)), in, w.data(), st, C, (const float *) nullptr, 1, 0.5f, out, (const float *) nullptr, 1, (const DStepSlot *) nullptr, (int64_t) 0);
                else {
                    launch(k_conv_n, dim3(nb(C), T), in, w.data(), st, C, 0.5f, out, (const float *) nullptr);
                    if (seq_) seq_note(in, st, C);
                    launch(k_conv_shift, dim3(nb(C)), in, T, st, C);
                }
                for (int t = 0; t < T; ++t) for (int c = 0; c < E; ++c) x[(size_t) t * E + c] = std::tanh(1.7f * out[(size_t) t * C + c % C] + (part < 2 ? 0.3f * x[(size_t) t * E + c] : 0.f));
            }
        }
        for (int t = 0; t < T; ++t) for (int i = 0; i < VOCAB; ++i) logit_.as<float>()[t * VOCAB + i] = x[(size_t) t * E + i * 7] * 3 + rows[(size_t) t * E + (i * 5) % E] * 4;
    }
    void decode(int y) { launch(k_embed_q8, dim3(1), emb_table, (int64_t) 0, &y, stg_.as<float>(), E); run(stg_.as<float>(), 1, false); ++n_past_; npast_[0] = n_past_; }
    const float * verify_seq(const int * toks, int T); void verify_keep(int n); void seq_note(const float *, float *, int);
    void topk_rows(int B, int K, int32_t * ids, float * vals) {
        for (int b = 0; b < B; ++b) {
            std::vector<int> o(VOCAB); for (int i = 0; i < VOCAB; ++i) o[i] = i;
            const float * l = logit_.as<float>() + b * VOCAB;
            std::stable_sort(o.begin(), o.end(), [&](int p, int q) { return l[p] > l[q]; });
            for (int i = 0; i < K; ++i) { ids[b * K + i] = o[i]; vals[b * K + i] = l[o[i]]; }
        }
    }
};
@METHODS@
struct Smp {   // top-k with one draw a token, as the counter sampler
    double temp; uint32_t seed; long i = 0; std::vector<int> took;
    int sample_topk(const int32_t * ids, const float * v, int K) {
        std::mt19937 g(seed + (uint32_t) i++ * 7919u);
        if (temp <= 0) return ids[0];
        double s = 0, r; for (int k = 0; k < K; ++k) s += std::exp((v[k] - v[0]) / temp);
        r = s * (g() / 4294967296.0);
        for (int k = 0; k < K; ++k) if ((r -= std::exp((v[k] - v[0]) / temp)) < 0) return ids[k];
        return ids[K - 1];
    }
    void accept(int y) { took.push_back(y); }
};
struct Tx { int eog; bool is_eog(int y) const { return y == eog; } std::string piece(int y, bool) const { return y == 39 ? std::string("<|content_text|>") : std::string(1, (char) ('A' + y % 26)) + (y % 3 ? "" : " "); } };
struct Req { std::vector<std::string> stop; bool plain_completion = false, whole = false; struct { bool stops(int) const { return false; } } fim; };
struct Out { std::string text, finish = "length", stop_word; int n_gen = 0; };
static size_t utf8_ok(const std::string & s) { return s.size(); }
static bool trim_new_stop(std::string & t, size_t before, const std::vector<std::string> & stop, std::string & word, size_t from) {
    if (from == std::string::npos) return false;
    for (auto & s : stop) { const size_t p = t.find(s, std::max(from, before > s.size() ? before - s.size() : 0)); if (p != std::string::npos) { word = s; t.resize(p); return true; } }
    return false;
}
struct Res { Out out; std::vector<int> took; std::vector<int32_t> cur; std::vector<float> st; int past; long steps, kept; std::vector<std::string> sent; };
static Res reply(const std::vector<int32_t> & prompt, int dmax, bool fixed, double temp, uint32_t seed, int max_new, int eog, std::vector<std::string> stop, int leave) {
    Inkling m; FlintSpec is_; is_.dmax = dmax; is_.mn = 4; is_.fixed = fixed;
    std::vector<int32_t> cur_; for (int t : prompt) { if (t < 0) { std::vector<float> img(E, 0.01f * (float) (-t % 13)); m.run(img.data(), 1, false); ++m.n_past_; } else m.decode(t); cur_.push_back(t); }
    Smp smp{temp, seed}; Tx txs{eog}, * tx = &txs; Req r; r.stop = stop; Out out; Res R;
    const int tkK = temp > 0 ? 8 : 1; int32_t tki[64]; float tkv[64];
    auto fetch = [&] { m.topk_rows(1, tkK, tki, tkv); }; fetch();
    size_t maxstop = 0; for (auto & x : stop) maxstop = std::max(maxstop, x.size());
    int calls = 0;
    auto on_text = [&](const std::string & s, bool) { R.sent.push_back(s); return ++calls != leave; };
    const bool spec = dmax > 0; const long before = m.steps;
    @LOOP@
    while (!spec && out.n_gen < max_new) {
        int32_t y = smp.sample_topk(tki, tkv, tkK);
        smp.accept(y);
        if (tx->is_eog(y) || r.fim.stops(y)) { out.finish = "stop"; break; }
        const size_t b = out.text.size();
        out.text += tx->piece(y, true); ++out.n_gen;
        const size_t tb = out.text.rfind("<|content_");
        if (trim_new_stop(out.text, b, r.stop, out.stop_word, tb != std::string::npos ? tb + 16 : tb)) { out.finish = "stop"; break; }
        if (out.n_gen >= max_new) break;
        if (!on_text(out.text.substr(0, out.text.size() - std::min(out.text.size(), maxstop ? maxstop - 1 : 0)), false)) { out.finish = "cancelled"; break; }
        m.decode(y); cur_.push_back(y); fetch();
    }
    R.out = out; R.took = smp.took; R.cur = cur_; R.past = m.n_past_; R.steps = m.steps - before; R.kept = is_.kept;
    for (auto & v : m.vis_) R.st.insert(R.st.end(), v.conv.v.begin(), v.conv.v.begin() + m.convn_);
    return R;
}
#define NEED(c) do { if (!(c)) { fprintf(stderr, "FAIL case %d: %s\n", n, #c); return 1; } } while (0)
int main() {
    std::mt19937 g(@SEED@); int n = 0; long fewer = 0, kept = 0, ends[4] = {};
    // verify_keep(k) of every length, against the same tokens read one at a time
    for (int T = 2; T <= 8; ++T) for (int k = 1; k <= T; ++k, ++n) {
        Inkling a, b; int t[8]; for (int & x : t) x = (int) (g() % VOCAB);
        for (int i = 0; i < 5; ++i) { const int y = (int) (g() % VOCAB); a.decode(y); b.decode(y); }
        const float * L = a.verify_seq(t, T); std::vector<float> l(L, L + T * VOCAB);
        for (int i = 0; i < k; ++i) { b.decode(t[i]); NEED(!std::memcmp(&l[i * VOCAB], b.logit_.p, VOCAB * 4)); }
        a.verify_keep(k);
        NEED(a.n_past_ == b.n_past_);
        for (int v = 0; v < VISITS; ++v) NEED(!std::memcmp(a.vis_[v].conv.p, b.vis_[v].conv.p, a.convn_ * 4));
    }
    for (int q = 0; q < @CASES@; ++q, ++n) {
        std::vector<int32_t> p; const int base = 4 + (int) (g() % 12);
        std::vector<int32_t> u; for (int i = 0; i < base; ++i) u.push_back((int) (g() % VOCAB));
        if (q % 3 == 1) { Inkling f; for (int i = 1; i < base; ++i) { int32_t id; float v; f.decode(u[i - 1]); f.topk_rows(1, 1, &id, &v); u[i] = id; } }   // text the model goes on with
        for (int k = 0; k < 3; ++k) { p.insert(p.end(), u.begin(), u.end()); if (q % 3 == 1) for (int i = 0; i < 3; ++i) p.push_back(-1 - (int) (g() % 1000)); }
        if (q % 3 == 1) p.insert(p.end(), u.begin(), u.end() - 1);   // the reply's first token completes what stands before a picture
        if (q % 4 == 0 && q % 3 != 1) p.push_back(39);
        const double temp = q % 2 ? 0.7 : 0; const uint32_t seed = g(); const int mx = 1 + (int) (g() % 60), eog = q % 5 ? -1 : (int) (g() % VOCAB), leave = q % 7 ? 0 : 1 + (int) (g() % 20);
        std::vector<std::string> stop; if (q % 4 == 0) stop = {std::string(1, (char) ('A' + g() % 26)) + std::string(1, (char) ('A' + g() % 26))};
        const Res a = reply(p, 0, false, temp, seed, mx, eog, stop, leave), b = reply(p, 1 + q % 7, q % 2 == 0, temp, seed, mx, eog, stop, leave);
        NEED(bad_id == 0);
        NEED(a.out.text == b.out.text); NEED(a.out.finish == b.out.finish); NEED(a.out.n_gen == b.out.n_gen); NEED(a.took == b.took); NEED(a.sent == b.sent);
        NEED(b.past == (int) b.cur.size());
        // the state is that of the tokens it says it holds: read them one at a time
        Inkling c; for (int t : b.cur) { if (t < 0) { std::vector<float> img(E, 0.01f * (float) (-t % 13)); c.run(img.data(), 1, false); } else c.decode(t); }
        size_t o = 0; for (auto & v : c.vis_) { NEED(!std::memcmp(v.conv.p, &b.st[o], c.convn_ * 4)); o += c.convn_; }
        NEED(b.cur.size() >= a.cur.size() && b.cur.size() <= a.cur.size() + 1 && std::equal(a.cur.begin(), a.cur.end(), b.cur.begin()));
        fewer += a.steps - b.steps; kept += b.kept; ++ends[a.out.finish == "stop" ? 0 : a.out.finish == "length" ? 1 : 2];
    }
    NEED(kept > 100); NEED(ends[0] && ends[1] && ends[2]);
    printf("ink spec: %d cases PASS (%ld drafts kept, %ld steps fewer; ended by stop %ld, length %ld, client %ld)\n", n, kept, fewer, ends[0], ends[1], ends[2]);
}
'''
code = CPP
for k, v in (("KERNELS", kernels), ("METHODS", methods), ("LOOP", loop), ("CASES", "1200"), ("SEED", sys.argv[1] if len(sys.argv) > 1 else "1")):
    code = code.replace("@%s@" % k, v)
with tempfile.TemporaryDirectory() as d:
    (Path(d) / "t.cpp").write_text(code)
    r = subprocess.run(["g++", "-std=c++17", "-O2", "-ffp-contract=off", "-w", "-I", str(ROOT / "src/models/flint"), "-I", str(ROOT / "src/core"), "-I", str(ROOT / "tools"),
                        str(Path(d) / "t.cpp"), "-o", str(Path(d) / "t")])
    sys.exit(r.returncode or subprocess.run([str(Path(d) / "t")]).returncode)
