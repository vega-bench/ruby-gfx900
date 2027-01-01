#include "base_cache.h"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace g9 {
namespace {

constexpr char MAGIC[8] = {'G', '9', 'B', 'A', 'S', 'E', '1', '\n'};
constexpr size_t MAX_TOKENS = (size_t) 1 << 22, MAX_ROWS = 4096;
struct Head { char magic[8]; uint64_t key, tokens, rows, state, sum; };   // sum: of all bytes after the head

// 64 bits at a time, four lanes: a few GB/s. Against damage, not against an attacker (the directory is the server's own)
struct Sum {
    uint64_t h[4] = {0x9ae16a3b2f90404full, 0xc3a5c85c97cb3127ull, 0xb492b66fbe98f273ull, 0x9ddfea08eb382d69ull};
    uint64_t len = 0;
    void add(const void * data, size_t n) {
        const uint8_t * p = (const uint8_t *) data;
        len += n;
        for (; n >= 32; p += 32, n -= 32) {
            uint64_t w[4];
            memcpy(w, p, 32);
            for (int i = 0; i < 4; ++i) { h[i] = (h[i] ^ w[i]) * 0x9e3779b97f4a7c15ull; h[i] ^= h[i] >> 29; }
        }
        for (; n; ++p, --n) h[0] = (h[0] ^ *p) * 0x100000001b3ull;
    }
    uint64_t get() const {
        uint64_t r = len;
        for (uint64_t x : h) { r = (r ^ x) * 0xff51afd7ed558ccdull; r ^= r >> 32; }
        return r;
    }
};
uint64_t sum_of(const void * p, size_t n) { Sum s; s.add(p, n); return s.get(); }

bool write_all(int fd, const void * data, size_t n) {
    const uint8_t * p = (const uint8_t *) data;
    while (n) {
        const ssize_t k = ::write(fd, p, std::min(n, (size_t) 16 << 20));
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return false;
        p += k; n -= (size_t) k;
    }
    return true;
}
bool read_all(int fd, void * data, size_t n) {
    uint8_t * p = (uint8_t *) data;
    while (n) {
        const ssize_t k = ::read(fd, p, std::min(n, (size_t) 16 << 20));
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return false;
        p += k; n -= (size_t) k;
    }
    return true;
}
struct Fd {
    int fd;
    explicit Fd(int f) : fd(f) {}
    ~Fd() { if (fd >= 0) ::close(fd); }
    Fd(const Fd &) = delete;
    Fd & operator=(const Fd &) = delete;
};
bool ours(const char * n) {   // 16 hex digits and .base, or the unfinished .tmp of one
    const size_t l = strlen(n);
    if (l < 21 || strspn(n, "0123456789abcdef") != 16) return false;
    return !strcmp(n + 16, ".base") || !strcmp(n + 16, ".base.tmp");
}
void sync_all(hipStream_t s, const std::vector<StateRegion> & a) {
    G9_CK(hipStreamSynchronize(s));
    for (auto & r : a) if (r.s) G9_CK(hipStreamSynchronize(r.s));
}

} // namespace

BaseCache::BaseCache(Options o, size_t state_bytes) : o_(std::move(o)), state_(state_bytes) {
    o_.disk = o_.dir.empty() ? 0 : std::max(o_.disk, o_.ram);
    if (!o_.dir.empty()) {
        try { open_dir(); } catch (...) { if (lock_fd_ >= 0) ::close(lock_fd_); throw; }
    }
    th_ = std::thread([this] { run(); });
}

BaseCache::~BaseCache() {
    { std::lock_guard<std::mutex> lk(mu_); stop_ = true; }
    cv_.notify_all();
    th_.join();   // writes what is not on the disk yet
    for (auto & e : items_) { if (e.card) (void) hipFree(e.card); if (e.ram) (void) hipHostFree(e.ram); }
    if (lock_fd_ >= 0) ::close(lock_fd_);
}

void BaseCache::open_dir() {
    if (::mkdir(o_.dir.c_str(), 0700) != 0 && errno != EEXIST) throw std::runtime_error("base prompts: cannot make " + o_.dir + ": " + strerror(errno));
    struct stat st{};
    if (::lstat(o_.dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) throw std::runtime_error("base prompts: " + o_.dir + " is not a directory");
    if (st.st_uid != ::geteuid() || (st.st_mode & 077)) throw std::runtime_error("base prompts: " + o_.dir + " must belong to the user of the server and be closed to others (chmod 700)");
    lock_fd_ = ::open(path("lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (lock_fd_ < 0 || ::flock(lock_fd_, LOCK_EX | LOCK_NB) != 0) throw std::runtime_error("base prompts: " + o_.dir + " is in use by another server");
    struct Found { std::string name; struct timespec t; };
    std::vector<Found> names;
    DIR * d = ::opendir(o_.dir.c_str());
    if (!d) throw std::runtime_error("base prompts: cannot read " + o_.dir);
    while (const dirent * de = ::readdir(d)) {
        if (!ours(de->d_name)) continue;
        struct stat fs{};
        if (::lstat(path(de->d_name).c_str(), &fs) != 0 || !S_ISREG(fs.st_mode)) continue;
        names.push_back({de->d_name, fs.st_mtim});
    }
    ::closedir(d);
    std::sort(names.begin(), names.end(), [](const Found & a, const Found & b) {
        return a.t.tv_sec != b.t.tv_sec ? a.t.tv_sec > b.t.tv_sec : a.t.tv_nsec > b.t.tv_nsec; });
    const uint64_t key = sum_of(o_.key.data(), o_.key.size());
    size_t old = 0;
    for (auto & f : names) {   // the lengths and tokens only; the rest is read, and its checksum looked at, when it is needed
        Entry e;
        bool ok = false;
        {
            Fd fd(::open(path(f.name).c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
            Head h{};
            struct stat fs{};
            if (f.name.size() == 21 && fd.fd >= 0 && ::fstat(fd.fd, &fs) == 0 && read_all(fd.fd, &h, sizeof h) && !memcmp(h.magic, MAGIC, 8) &&
                h.key == key && h.state == state_ && h.tokens > 0 && h.tokens <= MAX_TOKENS && h.rows > 0 && h.rows <= MAX_ROWS) {
                e.tokens.resize(h.tokens);
                std::vector<uint64_t> rb(h.rows);
                if (read_all(fd.fd, e.tokens.data(), h.tokens * 4) && read_all(fd.fd, rb.data(), h.rows * 8)) {
                    const uint64_t head = sizeof h + h.tokens * 4 + h.rows * 8;
                    uint64_t sum = state_;
                    ok = true;
                    for (uint64_t b : rb) { if (b > (uint64_t) fs.st_size) { ok = false; break; } sum += b; e.row_bytes.push_back((size_t) b); }
                    ok = ok && head + sum == (uint64_t) fs.st_size && disk_ + sum <= o_.disk;
                    e.bytes = (size_t) sum;
                }
            }
        }
        if (!ok) { ::unlink(path(f.name).c_str()); ++old; continue; }
        e.file = f.name;
        e.used = Clock::now();
        disk_ += e.bytes;
        items_.push_back(std::move(e));
    }
    if (old) fprintf(stderr, "g9 base prompts: %zu files of another model or engine, unfinished or over the budget removed\n", old);
}

BaseCache::It BaseCache::at(const std::vector<int32_t> & T, size_t n) {
    return std::find_if(items_.begin(), items_.end(), [&](const Entry & e) { return e.tokens.size() == n && n <= T.size() && std::equal(e.tokens.begin(), e.tokens.end(), T.begin()); });
}
void BaseCache::used_now(It e) {
    e->used = Clock::now();
    items_.splice(items_.begin(), items_, e);
    if (!e->file.empty()) (void) ::utimensat(AT_FDCWD, path(e->file).c_str(), nullptr, AT_SYMLINK_NOFOLLOW);   // the order after a restart
}
void BaseCache::drop_ram(Entry & e) { if (e.ram) { G9_CK(hipHostFree(e.ram)); e.ram = nullptr; ram_ -= e.bytes; } }
void BaseCache::drop_card(Entry & e) {
    if (!e.card) return;
    int cur = 0;
    G9_CK(hipGetDevice(&cur));
    G9_CK(hipSetDevice(o_.device));
    G9_CK(hipFree(e.card));
    G9_CK(hipSetDevice(cur));
    e.card = nullptr; card_ -= e.bytes;
}
void BaseCache::drop_file(Entry & e) { if (!e.file.empty()) { ::unlink(path(e.file).c_str()); e.file.clear(); disk_ -= e.bytes; } }
BaseCache::It BaseCache::erase_if_gone(It e) { return e->ram || e->card || !e->file.empty() || e->writing ? std::next(e) : items_.erase(e); }

bool BaseCache::room_ram(size_t bytes, const Entry * keep) {
    if (bytes > o_.ram) return false;
    for (auto it = items_.end(); ram_ + bytes > o_.ram && it != items_.begin();) {
        --it;
        if (&*it == keep || !it->ram || it->writing) continue;
        drop_ram(*it);
        if (it->file.empty()) drop_card(*it);   // a card copy alone would be lost with the next cooldown: the entry goes as a whole
        it = erase_if_gone(it);
    }
    return ram_ + bytes <= o_.ram;
}
bool BaseCache::room_card(size_t bytes, const Entry * keep) {
    if (bytes > o_.card) return false;
    for (auto it = items_.rbegin(); card_ + bytes > o_.card && it != items_.rend(); ++it) if (&*it != keep) drop_card(*it);
    size_t fr = 0, total = 0;
    return card_ + bytes <= o_.card && hipMemGetInfo(&fr, &total) == hipSuccess && fr >= bytes + o_.card_spare;
}
void BaseCache::to_card(Entry & e, hipStream_t s) {   // from its RAM copy; the caller's device is the stream's
    if (e.card || !e.ram || !room_card(e.bytes, &e)) return;
    uint8_t * p = nullptr;
    if (hipMalloc((void **) &p, e.bytes) != hipSuccess) { (void) hipGetLastError(); return; }
    e.card = p; card_ += e.bytes;
    G9_CK(hipMemcpyAsync(p, e.ram, e.bytes, hipMemcpyHostToDevice, s));
    G9_CK(hipStreamSynchronize(s));
}

bool BaseCache::touch(const std::vector<int32_t> & tokens, size_t n) {
    std::lock_guard<std::mutex> lk(mu_);
    const It e = at(tokens, n);
    if (e == items_.end()) return false;
    used_now(e);
    return true;
}

bool BaseCache::put(const std::vector<int32_t> & tokens, size_t n, const std::vector<StateRegion> & rows, const void * state, bool state_on_host, hipStream_t s) {
    if (!n || n > tokens.size() || rows.empty() || !state) return false;
    std::lock_guard<std::mutex> lk(mu_);
    if (at(tokens, n) != items_.end()) return true;
    Entry e;
    e.tokens.assign(tokens.begin(), tokens.begin() + n);
    e.bytes = state_;
    for (auto & r : rows) { e.row_bytes.push_back(r.bytes); e.bytes += r.bytes; }
    if (!room_ram(e.bytes, nullptr)) return false;
    if (hipHostMalloc((void **) &e.ram, e.bytes) != hipSuccess) { (void) hipGetLastError(); return false; }
    size_t off = 0;
    for (auto & r : rows) { G9_CK(hipMemcpyAsync(e.ram + off, r.dev, r.bytes, hipMemcpyDeviceToHost, r.s ? r.s : s)); off += r.bytes; }
    if (state_on_host) memcpy(e.ram + off, state, state_);
    else G9_CK(hipMemcpyAsync(e.ram + off, state, state_, hipMemcpyDeviceToHost, s));
    sync_all(s, rows);
    ram_ += e.bytes;
    e.used = Clock::now();
    items_.push_front(std::move(e));
    to_card(items_.front(), s);
    cv_.notify_all();   // the writer
    return true;
}

size_t BaseCache::find(const std::vector<int32_t> & T, size_t max_n) const {
    std::lock_guard<std::mutex> lk(mu_);
    size_t best = 0;
    for (auto & e : items_) {
        const size_t n = e.tokens.size();
        if (n > best && n <= max_n && n <= T.size() && std::equal(e.tokens.begin(), e.tokens.end(), T.begin())) best = n;
    }
    return best;
}

BaseCache::From BaseCache::load(const std::vector<int32_t> & T, size_t n, const std::vector<StateRegion> & rows, const std::vector<StateRegion> & state, hipStream_t s) {
    std::lock_guard<std::mutex> lk(mu_);
    const It e = at(T, n);
    if (e == items_.end()) return From::none;
    size_t sb = 0;
    for (auto & r : state) sb += r.bytes;
    bool fits = sb == state_ && rows.size() == e->row_bytes.size();
    for (size_t i = 0; fits && i < rows.size(); ++i) fits = rows[i].bytes == e->row_bytes[i];
    if (!fits) return From::none;
    From from = e->card ? From::card : e->ram ? From::ram : From::disk;
    if (from == From::disk && !read_file(*e)) {   // damaged, or larger than the budget; without room for the moment it stays
        if (e->bad || e->bytes > o_.ram) { drop_file(*e); erase_if_gone(e); }
        return From::none;
    }
    const uint8_t * src = e->card ? e->card : e->ram;
    const hipMemcpyKind k = e->card ? hipMemcpyDeviceToDevice : hipMemcpyHostToDevice;
    size_t off = 0;
    for (auto * v : {&rows, &state}) for (auto & r : *v) { G9_CK(hipMemcpyAsync(r.dev, src + off, r.bytes, k, r.s ? r.s : s)); off += r.bytes; }
    sync_all(s, rows);
    for (auto & r : state) if (r.s) G9_CK(hipStreamSynchronize(r.s));
    used_now(e);
    if (from != From::card) to_card(*e, s);
    return from;
}

BaseCache::Stats BaseCache::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    Stats t;
    for (auto & e : items_) { ++t.entries; t.on_card += e.card != nullptr; t.in_ram += e.ram != nullptr; t.on_disk += !e.file.empty(); }
    t.card = card_; t.ram = ram_; t.disk = disk_;
    return t;
}

void BaseCache::idle_check() {
    std::lock_guard<std::mutex> lk(mu_);
    const auto now = Clock::now();
    for (auto & e : items_) {
        const double idle = std::chrono::duration<double>(now - e.used).count();
        if (e.card && o_.card_idle > 0 && idle >= o_.card_idle) drop_card(e);
        if (e.ram && o_.ram_idle > 0 && idle >= o_.ram_idle && !e.file.empty() && !e.writing) { drop_card(e); drop_ram(e); }
    }
}

// ---- the disk

bool BaseCache::read_file(Entry & e) {   // into RAM
    if (e.file.empty() || !room_ram(e.bytes, &e)) return false;
    Fd fd(::open(path(e.file).c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
    Head h{};
    std::vector<int32_t> t(e.tokens.size());
    std::vector<uint64_t> rb(e.row_bytes.size());
    if (fd.fd < 0 || !read_all(fd.fd, &h, sizeof h) || h.tokens != t.size() || h.rows != rb.size() ||
        !read_all(fd.fd, t.data(), t.size() * 4) || !read_all(fd.fd, rb.data(), rb.size() * 8) || t != e.tokens) { e.bad = true; return false; }
    uint8_t * p = nullptr;
    if (hipHostMalloc((void **) &p, e.bytes) != hipSuccess) { (void) hipGetLastError(); return false; }
    Sum sum;
    sum.add(t.data(), t.size() * 4);
    sum.add(rb.data(), rb.size() * 8);
    bool ok = read_all(fd.fd, p, e.bytes);
    if (ok) { sum.add(p, e.bytes); ok = sum.get() == h.sum; }
    if (!ok) {
        e.bad = true;
        G9_CK(hipHostFree(p));
        fprintf(stderr, "g9 base prompts: a file is damaged: removed, the prompt is read again\n");
        return false;
    }
    e.ram = p; ram_ += e.bytes;
    return true;
}

void BaseCache::write_file(Entry & e) {
    Head h{};
    memcpy(h.magic, MAGIC, 8);
    h.key = sum_of(o_.key.data(), o_.key.size());
    h.tokens = e.tokens.size(); h.rows = e.row_bytes.size(); h.state = state_;
    const std::vector<uint64_t> rb(e.row_bytes.begin(), e.row_bytes.end());
    Sum sum;
    sum.add(e.tokens.data(), e.tokens.size() * 4);
    sum.add(rb.data(), rb.size() * 8);
    sum.add(e.ram, e.bytes);
    h.sum = sum.get();
    char name[32];
    snprintf(name, sizeof name, "%016" PRIx64 ".base", sum_of(e.tokens.data(), e.tokens.size() * 4));
    const std::string to = path(name), tmp = to + ".tmp";
    ::unlink(tmp.c_str());
    bool ok = false;
    {
        Fd fd(::open(tmp.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC | O_NOFOLLOW, 0600));
        ok = fd.fd >= 0 && write_all(fd.fd, &h, sizeof h) && write_all(fd.fd, e.tokens.data(), e.tokens.size() * 4) &&
             write_all(fd.fd, rb.data(), rb.size() * 8) && write_all(fd.fd, e.ram, e.bytes) && ::fsync(fd.fd) == 0;
        if (ok) (void) ::posix_fadvise(fd.fd, 0, 0, POSIX_FADV_DONTNEED);
    }
    ok = ok && ::rename(tmp.c_str(), to.c_str()) == 0;
    std::lock_guard<std::mutex> lk(mu_);
    if (ok) { e.file = name; disk_ += e.bytes; }
    else { fprintf(stderr, "g9 base prompts: cannot write to the directory (%s): kept in RAM only from now on\n", strerror(errno)); ::unlink(tmp.c_str()); o_.disk = 0; }
}

void BaseCache::run() {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        It w = items_.end();
        if (!o_.dir.empty() && o_.disk) for (auto it = items_.begin(); it != items_.end(); ++it) if (it->file.empty() && it->ram && it->bytes <= o_.disk) { w = it; break; }
        if (w != items_.end()) {
            for (auto it = items_.end(); disk_ + w->bytes > o_.disk && it != items_.begin();) {
                --it;
                if (it->ram || it->file.empty()) continue;   // what is in RAM fits the disk as a whole (disk >= ram)
                drop_file(*it);
                drop_card(*it);
                it = erase_if_gone(it);
            }
            w->writing = true;
            lk.unlock();
            write_file(*w);   // `writing` keeps the entry and its RAM copy
            lk.lock();
            w->writing = false;
            done_.notify_all();
            continue;
        }
        done_.notify_all();
        if (stop_) return;
        cv_.wait_for(lk, std::chrono::seconds(5));
        if (stop_) continue;
        lk.unlock();
        try { idle_check(); } catch (const std::exception & e) { fprintf(stderr, "g9 base prompts: %s\n", e.what()); }
        lk.lock();
    }
}

void BaseCache::flush() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.notify_all();
    done_.wait(lk, [&] {
        if (o_.dir.empty() || !o_.disk) return true;
        return std::none_of(items_.begin(), items_.end(), [&](const Entry & e) { return e.writing || (e.file.empty() && e.ram && e.bytes <= o_.disk); });
    });
}

} // namespace g9
