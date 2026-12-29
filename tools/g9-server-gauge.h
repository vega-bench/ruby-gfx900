// g9-server-gauge.h: the live prompt-read gauges of g9-server's /metrics (ruby_prefill_*), one state a slot.
// The engines call begin() when a slot starts reading a prompt, mark() from chunk_done after each chunk and end() when
// the read is over (done or failed); text() writes the Prometheus text. Two slots can read at once (the overlap reader
// beside a short prompt, a read nested in another's), so nothing here is shared between slots. Tested on the CPU in
// tools/g9-api-test.cpp. From glock2how's PR 36.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>
#include "g9-server-guard.h"

namespace g9gauge {

inline double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

class Prefill {
public:
    // slot starts reading: `left` tokens from position `from` (left: what the scheduler expects to read, an estimate
    // until the checkpoint is restored)
    void begin(int slot, int left, int from, double t = now_s()) {
        if (slot < 0) return;
        std::lock_guard<std::mutex> lk(mu_);
        if ((int) s_.size() <= slot) s_.resize(slot + 1);
        S & x = s_[slot];
        x = S();
        x.on = true; x.total = std::max(0, left); x.from = x.last_n = from; x.last_t = t; x.seq = ++seq_;
    }
    // chunk boundary: the slot's position is now n_past. The rate is the last chunk's: its tokens over its time.
    void mark(int slot, int n_past, double t = now_s()) {
        g9guard::beat();
        std::lock_guard<std::mutex> lk(mu_);
        if (slot < 0 || slot >= (int) s_.size() || !s_[slot].on) return;
        S & x = s_[slot];
        x.done = std::max(0, std::min(x.total, n_past - x.from));   // a checkpoint short of the estimate: 0 until past it
        if (t > x.last_t && n_past > x.last_n) { x.rate = (n_past - x.last_n) / (t - x.last_t); x.last_n = n_past; x.last_t = t; }
        else if (n_past < x.last_n) { x.last_n = n_past; x.last_t = t; }   // rewound: the next chunk's rate from here
    }
    void end(int slot) {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot >= 0 && slot < (int) s_.size()) s_[slot] = S();
    }
    void clear() {   // nothing in flight: a read that never reached end() is not shown as running
        std::lock_guard<std::mutex> lk(mu_);
        for (S & x : s_) x = S();
    }
    int reading() {
        std::lock_guard<std::mutex> lk(mu_);
        int n = 0;
        for (const S & x : s_) n += x.on;
        return n;
    }
    // one HELP and TYPE line a metric, then its samples: no label = the slot that started reading last (0 when none
    // reads), {slot="N"} = slot N, for slots 0 .. n_slots-1
    void text(std::string & out, int n_slots) {
        std::lock_guard<std::mutex> lk(mu_);
        int last = -1;
        for (int i = 0; i < (int) s_.size(); ++i) if (s_[i].on && (last < 0 || s_[i].seq > s_[last].seq)) last = i;
        const S none;
        auto at = [&](int i) -> const S & { return i >= 0 && i < (int) s_.size() && s_[i].on ? s_[i] : none; };
        struct F { const char * name, * help; double (*v)(const S &); };
        static const F fs[] = {
            {"ruby_prefill_progress", "Prompt read progress, 0..1: tokens read of the tokens to read (no label: the slot that started reading last).",
             [](const S & x) { return x.total > 0 ? std::min(1.0, (double) x.done / x.total) : 0.0; }},
            {"ruby_prefill_tok_s", "Prompt read rate over the last chunk, tok/s (0 until the first chunk is read).", [](const S & x) { return x.rate; }},
            {"ruby_prefill_tokens_done", "Prompt tokens read so far.", [](const S & x) { return (double) x.done; }},
            {"ruby_prefill_tokens_total", "Prompt tokens to read (0: not reading).", [](const S & x) { return (double) x.total; }},
        };
        char b[256];
        for (const F & f : fs) {
            snprintf(b, sizeof b, "# HELP %s %s\n# TYPE %s gauge\n%s %.10g\n", f.name, f.help, f.name, f.name, f.v(at(last)));
            out += b;
            for (int i = 0; i < n_slots; ++i) { snprintf(b, sizeof b, "%s{slot=\"%d\"} %.10g\n", f.name, i, f.v(at(i))); out += b; }
        }
        snprintf(b, sizeof b, "# HELP ruby_prefill_slot The slot that started reading last (-1: none reads).\n# TYPE ruby_prefill_slot gauge\nruby_prefill_slot %d\n", last);
        out += b;
    }

private:
    struct S { bool on = false; int total = 0, from = 0, done = 0, last_n = 0; double last_t = 0, rate = 0; unsigned long long seq = 0; };
    std::mutex mu_;
    std::vector<S> s_;
    unsigned long long seq_ = 0;
};

}  // namespace g9gauge
