// BaseCache on a card with small made-up regions: what is put comes back bit for bit from the card, the RAM and the disk; a prompt
// that differs does not match; budgets and idle times; damaged, foreign and half-written files; the directory's rights.
#include "base_cache.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <dirent.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
using namespace g9;
static int fails = 0;
static void check(bool ok, const char * what) { printf("%s %s\n", ok ? "PASS" : "FAIL", what); fails += !ok; }
constexpr size_t MB = 1 << 20, ROW = 4096, STATE = 3 * MB;

struct Rig {   // "KV": two layers of ROW bytes a token; one state in two regions
    hipStream_t s = nullptr;
    uint8_t * kv[2], * st[2];
    static constexpr size_t N = 1024;
    Rig() {
        G9_CK(hipStreamCreate(&s));
        for (auto & p : kv) G9_CK(hipMalloc((void **) &p, N * ROW));
        for (auto & p : st) G9_CK(hipMalloc((void **) &p, STATE / 2));
    }
    std::vector<StateRegion> rows(size_t n) { return {{kv[0], n * ROW}, {kv[1], n * ROW}}; }
    std::vector<StateRegion> state() { return {{st[0], STATE / 2}, {st[1], STATE / 2}}; }
    static std::vector<uint8_t> bytes(unsigned seed, size_t n) { std::vector<uint8_t> v(n); srand(seed); for (auto & b : v) b = (uint8_t) rand(); return v; }
    void fill(unsigned seed) {
        for (int i = 0; i < 2; ++i) { const auto v = bytes(seed + i, N * ROW); G9_CK(hipMemcpy(kv[i], v.data(), v.size(), hipMemcpyHostToDevice)); }
    }
    void wipe() { for (auto p : kv) G9_CK(hipMemset(p, 0, N * ROW)); for (auto p : st) G9_CK(hipMemset(p, 0, STATE / 2)); }
    bool holds(unsigned seed, size_t n) {
        bool ok = true;
        std::vector<uint8_t> g(N * ROW);
        for (int i = 0; i < 2; ++i) { const auto v = bytes(seed + i, N * ROW); G9_CK(hipMemcpy(g.data(), kv[i], n * ROW, hipMemcpyDeviceToHost)); ok &= !memcmp(g.data(), v.data(), n * ROW); }
        const auto w = bytes(seed + 9, STATE);
        for (int i = 0; i < 2; ++i) { G9_CK(hipMemcpy(g.data(), st[i], STATE / 2, hipMemcpyDeviceToHost)); ok &= !memcmp(g.data(), w.data() + i * (STATE / 2), STATE / 2); }
        return ok;
    }
};
static std::vector<int32_t> toks(int seed, size_t n) { std::vector<int32_t> t(n); for (size_t i = 0; i < n; ++i) t[i] = (int32_t) (i < 40 ? i : seed * 7919 + i); return t; }
static std::vector<std::string> files(const std::string & d) {
    std::vector<std::string> v;
    DIR * h = opendir(d.c_str());
    while (dirent * e = readdir(h)) if (strstr(e->d_name, ".base")) v.push_back(d + "/" + e->d_name);
    closedir(h);
    return v;
}
static bool throws(BaseCache::Options o) { try { BaseCache c(o, STATE); return false; } catch (const std::runtime_error &) { return true; } }

int main() {
    char tmp[] = "/tmp/g9-base-XXXXXX";
    const std::string root = mkdtemp(tmp), dir = root + "/base";
    Rig r;
    const size_t n = 512, size = 2 * n * ROW + STATE;   // 7 MB an entry
    using From = BaseCache::From;
    auto put = [&](BaseCache & c, int seed) { r.fill(100 * seed); const auto s = Rig::bytes(100 * seed + 9, STATE); return c.put(toks(seed, n + 50), n, r.rows(n), s.data(), true, r.s); };
    auto get = [&](BaseCache & c, int seed, From want) { r.wipe(); return c.find(toks(seed, n + 9), n + 8) == n && c.load(toks(seed, n + 9), n, r.rows(n), r.state(), r.s) == want && r.holds(100 * seed, n); };
    BaseCache::Options o;
    o.ram = 3 * size; o.key = "a";
    {
        BaseCache c(o, STATE);
        check(put(c, 1) && put(c, 2), "two prompts are kept");
        check(get(c, 1, From::ram) && get(c, 2, From::ram), "both come back from RAM, bit for bit");
        auto t = toks(1, n + 9);
        t[n - 1] ^= 1;
        check(c.find(t, n + 8) == 0 && c.load(t, n, r.rows(n), r.state(), r.s) == From::none, "one other token: no match");
        check(c.find(toks(1, n), n - 1) == 0, "never longer than asked for");
        r.wipe();
        check(c.load(toks(1, n), n, r.rows(n - 1), r.state(), r.s) == From::none && !r.holds(100, n), "other sizes: nothing is copied");
        put(c, 3);
        check(c.touch(toks(1, n + 1), n), "touch finds a kept one");
        put(c, 4);
        check(c.find(toks(2, n + 1), n) == 0 && c.find(toks(1, n + 1), n) == n && c.stats().entries == 3, "full: the one unused longest goes");
        o.ram = size - 1;
        BaseCache d(o, STATE);
        check(!put(d, 1) && d.stats().entries == 0, "larger than the budget: not kept");
        o.ram = 3 * size;
    }
    {
        o.card = 2 * size; o.card_idle = 1; o.card_spare = 0;
        BaseCache c(o, STATE);
        put(c, 1); put(c, 2); put(c, 3);
        check(c.stats().on_card == 2 && c.stats().in_ram == 3, "the card holds as many as its budget");
        check(get(c, 3, From::card) && get(c, 1, From::ram) && get(c, 1, From::card), "from the card, and back onto it when used");
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        c.idle_check();
        check(c.stats().on_card == 0 && c.stats().card == 0 && get(c, 1, From::ram), "idle: the card's copy is freed, the RAM's stays");
        o.card_spare = (size_t) 1 << 40;
        BaseCache d(o, STATE);
        put(d, 1);
        check(d.stats().on_card == 0, "no copy on a card without spare room");
        o.card = 0;
    }
    {
        o.dir = dir;
        {
            BaseCache c(o, STATE);
            put(c, 1); put(c, 2);
            c.flush();
            check(c.stats().on_disk == 2 && files(dir).size() == 2, "both are written");
            check(throws(o), "a second server cannot take the same directory");
            o.ram_idle = 1;
        }
        struct stat st{};
        ::stat(files(dir)[0].c_str(), &st);
        check((st.st_mode & 0777) == 0600, "files are closed to others");
        {
            BaseCache c(o, STATE);
            check(c.stats().on_disk == 2 && c.stats().in_ram == 0, "after a restart they are found, and not read yet");
            check(get(c, 1, From::disk) && get(c, 1, From::ram), "from the disk, then from RAM");
            std::this_thread::sleep_for(std::chrono::milliseconds(1100));
            c.idle_check();
            check(c.stats().in_ram == 0 && c.stats().ram == 0 && get(c, 1, From::disk), "idle: RAM is freed, the disk has it");
        }
        for (auto & f : files(dir)) { FILE * h = fopen(f.c_str(), "r+b"); fseek(h, -5000, SEEK_END); const int b = fgetc(h); fseek(h, -5000, SEEK_END); fputc(b ^ 1, h); fclose(h); }
        {
            BaseCache c(o, STATE);
            r.wipe();
            check(c.find(toks(2, n + 9), n) == n && c.load(toks(2, n + 9), n, r.rows(n), r.state(), r.s) == From::none && !r.holds(200, n) && c.find(toks(2, n + 9), n) == 0,
                  "one flipped bit: not used, and forgotten");
            check(put(c, 2) && get(c, 2, From::ram), "it is kept again after it was read");
            c.flush();
        }
        ::truncate(files(dir)[0].c_str(), 1000);   // before the unfinished one is there: files() lists that too
        fclose(fopen((dir + "/0123456789abcdef.base.tmp").c_str(), "w"));
        fclose(fopen((dir + "/notes.txt").c_str(), "w"));
        const size_t before = files(dir).size();
        { BaseCache c(o, STATE); check(c.stats().on_disk == before - 2 && files(dir).size() == before - 2, "short and unfinished files are removed"); put(c, 5); c.flush(); }
        o.key = "b";
        { BaseCache c(o, STATE); check(c.stats().entries == 0 && files(dir).empty(), "files of another engine or model are removed"); }
        check(::access((dir + "/notes.txt").c_str(), F_OK) == 0, "a file that is not ours stays");
        {
            o.ram = size; o.disk = 2 * size; o.ram_idle = 0;
            BaseCache c(o, STATE);
            for (int i = 1; i <= 4; ++i) { put(c, i); c.flush(); }
            check(c.stats().on_disk == 2 && files(dir).size() == 2 && c.stats().in_ram == 1 && get(c, 4, From::ram) && get(c, 3, From::disk), "the disk's budget holds too");
        }
        ::chmod(dir.c_str(), 0755);
        check(throws(o), "a directory open to others is refused");
        ::chmod(dir.c_str(), 0700);
        o.dir = root + "/link";
        if (::symlink(dir.c_str(), o.dir.c_str()) == 0) check(throws(o), "a link instead of a directory is refused");
    }
    if (system(("rm -r " + root).c_str())) return 2;
    printf("BASE-FAILS=%d\n", fails);
    return fails != 0;
}
