// g9-server-guard.h: how the server behaves when it is full, stuck or told to stop. No GPU calls in here.
//   full      a chat request over the slots plus G9_QUEUE_MAX waiting ones (256; 0: no limit) is refused at once, with
//             Retry-After. Every waiting request holds a connection thread, so without a limit /health stopped answering too
//   stuck     G9_HEALTH_STALL seconds (300; 0: off) with a request running and no token or prompt chunk: /health answers 503
//   stopping  SIGTERM or SIGINT: no new requests, G9_STOP_WAIT seconds (8; docker stop kills after 10) for the running
//             ones, then they end with an error. A second signal ends the process at once
#pragma once
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>

namespace g9guard {

inline int env_int(const char * name, int def) {
    const char * v = getenv(name);
    if (!v || !*v) return def;
    char * e = nullptr;
    errno = 0;
    const long n = strtol(v, &e, 10);
    if (*e || errno || n < 0 || n > 1000000) { fprintf(stderr, "g9-server: %s=%s is not a number from 0 to 1000000: %d is used\n", name, v, def); return def; }
    return (int) n;
}
inline long long now_ms() { return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---- progress
inline std::atomic<long long> last_beat{0};
inline void beat() { last_beat.store(now_ms(), std::memory_order_relaxed); }
// seconds without progress when that is too long, else 0
inline int stalled_s(int running, int limit_s, long long now = now_ms()) {
    if (running <= 0 || limit_s <= 0) return 0;
    const long long s = (now - last_beat.load(std::memory_order_relaxed)) / 1000;
    return s >= limit_s ? (int) std::min<long long>(s, INT_MAX) : 0;
}

// ---- places: one a chat request, from its headers until its last byte is sent
inline std::atomic<int> places{0};
inline thread_local bool holds = false;   // httplib answers one request at a time on a thread, streams included
inline void leave() { if (holds) { holds = false; --places; } }
inline bool enter(int max) {   // max 0: no limit
    leave();                   // a request whose answer was never written
    if (++places > max && max > 0) { --places; return false; }
    return holds = true;
}

// ---- running requests, so that stopping can end them
inline std::mutex run_mu;
inline std::list<std::shared_ptr<std::atomic<bool>>> running;
inline std::atomic<bool> stopping{false}, ended{false}, serving{false};
struct Running {
    std::list<std::shared_ptr<std::atomic<bool>>>::iterator it;
    bool on = false;
    explicit Running(const std::shared_ptr<std::atomic<bool>> & gone) {
        if (!gone) return;
        std::lock_guard<std::mutex> lk(run_mu);
        it = running.insert(running.end(), gone); on = true;
        if (ended) gone->store(true);
    }
    ~Running() { if (on) { std::lock_guard<std::mutex> lk(run_mu); running.erase(it); } }
    Running(const Running &) = delete;
};

inline int sig_pipe[2] = {-1, -1};
inline void on_signal(int) {
    const int e = errno;
    const char c = 1;
    if (write(sig_pipe[1], &c, 1) < 0) {}
    errno = e;
}
inline bool wait_empty(int ms) {
    for (const long long end = now_ms() + ms; places.load() > 0;) {
        if (now_ms() >= end) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return true;
}
inline void stop_thread() {
    char c;
    while (read(sig_pipe[0], &c, 1) < 0 && errno == EINTR) {}
    if (!serving) { fprintf(stderr, "g9-server: stopped while loading\n"); fflush(nullptr); _exit(143); }
    stopping = true;
    std::thread([] { char d; while (read(sig_pipe[0], &d, 1) < 0 && errno == EINTR) {} _exit(130); }).detach();
    const int n = places.load(), wait = env_int("G9_STOP_WAIT", 8);
    fprintf(stderr, "g9-server: stopping: %d request%s running, up to %d s to finish\n", n, n == 1 ? "" : "s", wait);
    if (!wait_empty(wait * 1000)) {
        { std::lock_guard<std::mutex> lk(run_mu); ended = true; for (auto & g : running) g->store(true); }
        fprintf(stderr, "g9-server: stopping: %d ended early\n", places.load());
        wait_empty(1000);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(200));   // a whole reply gives its place back just before it is written
    fprintf(stderr, "g9-server: stopped\n");
    fflush(nullptr);
    _exit(0);   // the driver frees the cards; tearing HIP down by hand could wait for a card that hangs
}
// as process 1 of a container the default action of SIGTERM does not happen: docker stop always waited, then killed
inline void install() {
    if (pipe(sig_pipe) != 0) return;
    std::thread(stop_thread).detach();
    struct sigaction a = {};
    a.sa_handler = on_signal;
    a.sa_flags = SA_RESTART;
    sigaction(SIGTERM, &a, nullptr);
    sigaction(SIGINT, &a, nullptr);
}

}   // namespace g9guard
