// Base prompts (--base-cache): the state at the end of a system prompt with its tools, kept apart from the conversations, so
// that no chat pushes it out. An agent sends the same 10,000 tokens with every new chat; reading them takes tens of seconds,
// copying them back a fraction of one.
//
// An entry is the tokens [0, n), the KV rows for them and one checkpoint's state. It is found by its tokens alone: a prompt that
// differs anywhere before n does not match. Nothing here knows which client a prompt came from.
//
// Three places, each with a budget; the least recently used entry leaves each of them first:
//   card   a copy in VRAM (optional). After `card_idle` seconds without use it is freed.
//   ram    pinned host memory. After `ram_idle` seconds without use it is freed, if the entry is on the disk.
//   disk   a file an entry (optional). It outlives the server. A file is used only by a server with the same `key`
//          (model, engine, settings), and only when its checksum is right.
// An entry that is in no place any more is gone. Files hold the text of the prompts as token ids: the directory must belong to the
// user of the server and be closed to everybody else.
//
// Every function may be called from any thread. The copies run on the caller's stream and are done when the call returns.
#pragma once
#include <condition_variable>
#include <cstdint>
#include <list>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "ckpt.h"

namespace g9 {

class BaseCache {
public:
    struct Options {
        size_t ram = 0, card = 0, disk = 0;        // bytes; disk: at least as much as ram
        int card_idle = 600, ram_idle = 0;         // seconds; 0: never
        size_t card_spare = (size_t) 1 << 30;      // VRAM that stays free
        int device = 0;
        std::string dir;                           // empty: no disk
        std::string key;
    };
    struct Stats { size_t entries = 0, on_card = 0, in_ram = 0, on_disk = 0, card = 0, ram = 0, disk = 0; };
    enum class From { none, card, ram, disk };

    BaseCache(Options o, size_t state_bytes);      // reads the directory's list; throws when it cannot be used safely
    ~BaseCache();                                  // waits for a file that is being written
    BaseCache(const BaseCache &) = delete;
    BaseCache & operator=(const BaseCache &) = delete;

    // is tokens[0, n) kept? Then it counts as used now
    bool touch(const std::vector<int32_t> & tokens, size_t n);
    // keep tokens[0, n): `rows` are the KV regions for n tokens, `state` one checkpoint's bytes (host or card). False: no room
    bool put(const std::vector<int32_t> & tokens, size_t n, const std::vector<StateRegion> & rows, const void * state, bool state_on_host, hipStream_t s);
    // the longest entry that is a prefix of T and at most max_n long (0: none)
    size_t find(const std::vector<int32_t> & T, size_t max_n) const;
    // copy the entry T[0, n) (a length find() gave) into the regions. From::none: it is gone or its file is damaged; the regions
    // are as they were, the caller reads the prompt
    From load(const std::vector<int32_t> & T, size_t n, const std::vector<StateRegion> & rows, const std::vector<StateRegion> & state, hipStream_t s);
    Stats stats() const;
    void idle_check();                             // what the timer does every few seconds (public for the test)
    void flush();                                  // waits until every file is written

private:
    using Clock = std::chrono::steady_clock;
    struct Entry {
        std::vector<int32_t> tokens;
        std::vector<size_t> row_bytes;
        size_t bytes = 0;                          // rows, then the state
        uint8_t * card = nullptr, * ram = nullptr;
        std::string file;                          // its name in the directory once written
        bool writing = false, bad = false;         // bad: its file is damaged
        Clock::time_point used;
    };
    using It = std::list<Entry>::iterator;
    It at(const std::vector<int32_t> & T, size_t n);
    void used_now(It e);
    bool room_ram(size_t bytes, const Entry * keep);
    bool room_card(size_t bytes, const Entry * keep);
    void drop_ram(Entry & e);
    void drop_card(Entry & e);
    void drop_file(Entry & e);
    It erase_if_gone(It e);
    void to_card(Entry & e, hipStream_t s);
    bool read_file(Entry & e);
    void write_file(Entry & e);                    // on the writer thread, without the lock
    void open_dir();
    void run();
    std::string path(const std::string & name) const { return o_.dir + "/" + name; }

    Options o_;
    size_t state_;
    size_t ram_ = 0, card_ = 0, disk_ = 0;
    std::list<Entry> items_;                       // front = most recently used
    int lock_fd_ = -1;
    bool stop_ = false;
    mutable std::mutex mu_;
    std::condition_variable cv_, done_;
    std::thread th_;
};

} // namespace g9
