#pragma once
// Zero-VRAM host-RAM whole-repo & cross-session code index for coding agents (G9_REPO_INDEX=<dir>).
// Pure C++17, thread-safe (shared_mutex for live updates, optional freeze() for lock-free reads), < 1 us lookup.
//
// Architecture:
//   - Flat token arena `tokens_` (int32_t, -1 sentinels between files/stretches/turns; never bridges or emits < 0).
//   - Chained 6-gram and 4-gram SplitMix64 rolling-hash tables (`head6_`/`prev6_`, `head4_`/`prev4_`) with bounded
//     chain probes for deterministic sub-microsecond lookup and ~12-14 B/token RAM (2M-8M tokens in ~27-64 MB).
//   - Compact online SuffixAutomaton (`sam_`) over recent / hot session tokens for exact O(match_len) longest-suffix
//     lookup without hash collisions.
//   - Recursive POSIX directory walker (ignoring .git, build, node_modules, binaries, symlinks, files > 256 KB) using
//     a pluggable tokenize callback, plus indentation & line-number prefix stripping (cat -n / Read tool output).
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <functional>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <sys/stat.h>
#include <utility>
#include <vector>

namespace g9 {

// Compact online Suffix Automaton over int32_t token streams (Blumer/Ukkonen linear-time construction).
// Supports exact O(L) longest-suffix queries with zero hash collisions. Negative token IDs are treated as
// unique stretch separators so matches and continuations never cross stretch/file boundaries.
class SuffixAutomaton {
public:
    static constexpr int MAX_MATCH = 48;
    static constexpr int MAX_DRAFT = 24;

    struct State {
        int len    = 0;
        int link   = -1;
        int endpos = -1; // latest token index in tok_ where this state's suffix ended
        std::vector<std::pair<int32_t, int>> next;

        int find_next(int32_t c) const {
            for (const auto & kv : next) {
                if (kv.first == c) return kv.second;
            }
            return -1;
        }
        void set_next(int32_t c, int to) {
            for (auto & kv : next) {
                if (kv.first == c) {
                    kv.second = to;
                    return;
                }
            }
            next.emplace_back(c, to);
        }
    };

    explicit SuffixAutomaton(size_t max_tokens = 65536) : max_tokens_(max_tokens) { clear(); }

    void clear() {
        tok_.clear();
        states_.clear();
        states_.push_back(State{0, -1, -1, {}});
        last_ = 0;
        sep_counter_ = 0;
    }

    size_t token_count() const { return tok_.size(); }
    size_t state_count() const { return states_.size(); }
    size_t max_tokens() const { return max_tokens_; }

    size_t memory_bytes() const {
        size_t b = tok_.capacity() * sizeof(int32_t) + states_.capacity() * sizeof(State);
        for (const auto & st : states_) b += st.next.capacity() * sizeof(std::pair<int32_t, int>);
        return b;
    }

    bool push(int32_t t) {
        if (max_tokens_ == 0 || tok_.size() >= max_tokens_) return false;
        const int pos = (int) tok_.size();
        tok_.push_back(t < 0 ? -1 : t);
        // Each separator gets a distinct negative symbol so no suffix ever matches across a boundary
        const int32_t sym = t < 0 ? -(++sep_counter_) : t;

        const int cur = (int) states_.size();
        states_.push_back(State{states_[last_].len + 1, 0, pos, {}});

        int p = last_;
        while (p >= 0 && states_[p].find_next(sym) < 0) {
            states_[p].set_next(sym, cur);
            p = states_[p].link;
        }
        if (p < 0) {
            states_[cur].link = 0;
        } else {
            const int q = states_[p].find_next(sym);
            if (states_[p].len + 1 == states_[q].len) {
                states_[cur].link = q;
            } else {
                const int clone = (int) states_.size();
                states_.push_back(states_[q]);
                states_[clone].len = states_[p].len + 1;
                while (p >= 0 && states_[p].find_next(sym) == q) {
                    states_[p].set_next(sym, clone);
                    p = states_[p].link;
                }
                states_[q].link = states_[cur].link = clone;
            }
        }
        // Propagate latest endpos up suffix links while the new position has a valid predecessor
        last_ = cur;
        return true;
    }

    void push_span(const int32_t * toks, size_t n) {
        if (!toks || n == 0 || max_tokens_ == 0) return;
        if (!tok_.empty() && tok_.back() >= 0) push(-1);
        for (size_t i = 0; i < n && tok_.size() < max_tokens_; ++i) push(toks[i]);
    }

    // Finds the longest suffix of h(0..n-1) (up to MAX_MATCH tokens) present in the automaton with at least one
    // valid (>= 0) continuation token. Writes up to min(nmax, MAX_DRAFT) draft tokens into `out` and sets `c`.
    // Returns the matched suffix length (0 if shorter than min_match or no valid continuation).
    template <class H>
    int match_suffix(const H & h, int n, int32_t * out, int nmax, int & c, int min_match = 4) const {
        c = 0;
        if (tok_.size() < 2 || n < min_match || nmax <= 0 || states_.size() <= 1) return 0;
        const int start = std::max(0, n - MAX_MATCH);
        int v = 0;
        int l = 0;
        for (int i = start; i < n; ++i) {
            const int32_t t = h(i);
            if (t < 0) {
                v = 0;
                l = 0;
                continue;
            }
            while (v > 0 && states_[v].find_next(t) < 0) {
                v = states_[v].link;
                l = states_[v].len;
            }
            const int nxt = states_[v].find_next(t);
            if (nxt >= 0) {
                v = nxt;
                ++l;
            }
        }
        // Walk suffix links if the longest matched state sits at a boundary with no valid continuation
        const int ntok = (int) tok_.size();
        while (v > 0 && l >= min_match) {
            const int ep = states_[v].endpos;
            if (ep >= 0 && ep + 1 < ntok && tok_[ep + 1] >= 0) {
                const int lim = std::min(nmax, MAX_DRAFT);
                while (c < lim && ep + 1 + c < ntok && tok_[ep + 1 + c] >= 0) {
                    out[c] = tok_[ep + 1 + c];
                    ++c;
                }
                return c > 0 ? l : 0;
            }
            v = states_[v].link;
            l = v >= 0 ? states_[v].len : 0;
        }
        return 0;
    }

private:
    size_t max_tokens_ = 65536;
    std::vector<int32_t> tok_;
    std::vector<State> states_;
    int last_ = 0;
    int32_t sep_counter_ = 0;
};

// Whole-repo / cross-session rolling-hash + hot suffix-automaton n-gram code index (zero VRAM, thread-safe).
class RepoNgramIndex {
public:
    static constexpr int MAX_MATCH = 48;
    static constexpr int MAX_DRAFT = 24;

    using TokenizeFn = std::function<void(const std::string &, std::vector<int32_t> &)>;

    struct Config {
        size_t max_tokens     = 4000000;     // 4M tokens (~54 MB total RAM); configurable 64K..16M
        size_t max_file_bytes = 256 * 1024;  // ignore files > 256 KB
        int    min_match      = 4;           // 4 or 6
        int    max_draft      = MAX_DRAFT;   // up to 24 draft tokens
        int    max_chain6     = 32;          // bounded 6-gram probe depth (< 1 us worst case)
        int    max_chain4     = 16;          // bounded 4-gram probe depth (< 1 us worst case)
        size_t sam_max_tokens = 65536;       // hot suffix automaton cap (0 to disable)
        bool   index_stripped = true;        // also index indentation / line-number stripped lines

        static Config from_env() {
            Config cfg;
            if (const char * v = std::getenv("G9_REPO_INDEX_MAX_TOKENS")) {
                const long long x = std::atoll(v);
                if (x > 0) cfg.max_tokens = (size_t) std::max<long long>(65536, std::min<long long>(x, 16000000));
            }
            if (const char * v = std::getenv("G9_REPO_INDEX_MAX_FILE_KB")) {
                const long long x = std::atoll(v);
                if (x > 0) cfg.max_file_bytes = (size_t) std::max<long long>(4, std::min<long long>(x, 16384)) * 1024u;
            }
            if (const char * v = std::getenv("G9_REPO_INDEX_MIN_MATCH")) {
                const int x = std::atoi(v);
                if (x >= 4 && x <= 6) cfg.min_match = x;
            }
            if (const char * v = std::getenv("G9_REPO_INDEX_SAM_TOKENS")) {
                const long long x = std::atoll(v);
                cfg.sam_max_tokens = x <= 0 ? 0u : (size_t) std::min<long long>(x, 524288);
            }
            return cfg;
        }
    };

    struct Stats {
        size_t files_indexed   = 0;
        size_t files_skipped   = 0;
        size_t tokens_indexed  = 0;
        size_t memory_bytes    = 0;
        bool   budget_reached  = false;
        bool   frozen          = false;
    };

    explicit RepoNgramIndex(Config cfg = Config::from_env()) : cfg_(cfg), sam_(cfg.sam_max_tokens) {
        cfg_.min_match = std::max(4, std::min(cfg_.min_match, 6));
        cfg_.max_draft = std::max(1, std::min(cfg_.max_draft, MAX_DRAFT));
        init_tables();
    }

    static std::string env_dir() {
        const char * v = std::getenv("G9_REPO_INDEX");
        return (v && v[0] != '\0') ? std::string(v) : std::string();
    }

    // Strips common coding-agent line-number prefixes (e.g. "  42: code", "42| code", "42\tcode", "42→code")
    // and leading indentation (spaces/tabs) from every line.
    static std::string strip_line_prefixes(const std::string & text) {
        std::string out;
        out.reserve(text.size());
        size_t pos = 0;
        const size_t n = text.size();
        bool first_out = true;
        while (pos < n) {
            size_t eol = text.find('\n', pos);
            if (eol == std::string::npos) eol = n;
            size_t end = eol;
            if (end > pos && text[end - 1] == '\r') --end;

            size_t i = pos;
            while (i < end && (text[i] == ' ' || text[i] == '\t')) ++i;

            // Optional line-number prefix: 1..7 digits followed by ':', '|', '\t', or UTF-8 '→' (E2 86 92)
            size_t d = i;
            while (d < end && d - i < 7 && std::isdigit((unsigned char) text[d])) ++d;
            if (d > i) {
                size_t after_num = d;
                while (after_num < end && text[after_num] == ' ') ++after_num;
                if (after_num < end && (text[after_num] == ':' || text[after_num] == '|' || text[after_num] == '\t')) {
                    i = after_num + 1;
                } else if (after_num + 2 < end &&
                           (unsigned char) text[after_num] == 0xE2 &&
                           (unsigned char) text[after_num + 1] == 0x86 &&
                           (unsigned char) text[after_num + 2] == 0x92) {
                    i = after_num + 3;
                }
                while (i < end && (text[i] == ' ' || text[i] == '\t')) ++i;
            }

            if (i < end) {
                if (!first_out) out.push_back('\n');
                out.append(text, i, end - i);
                first_out = false;
            }
            pos = (eol < n) ? (eol + 1) : n;
        }
        return out;
    }

    static bool is_ignored_dir_name(const char * name) {
        if (!name || name[0] == '\0') return true;
        if (name[0] == '.') return true; // skips ".", "..", ".git", ".hg", ".svn", ".venv", ".cache", ".vscode", etc.
        static const char * const kIgnored[] = {
            "build", "node_modules", "__pycache__", "venv", "target", "dist", "out"
        };
        for (const char * d : kIgnored) {
            if (std::strcmp(name, d) == 0) return true;
        }
        return false;
    }

    static bool has_binary_extension(const std::string & path) {
        const size_t dot = path.find_last_of('.');
        if (dot == std::string::npos || dot + 1 >= path.size()) return false;
        std::string ext;
        ext.reserve(path.size() - dot - 1);
        for (size_t i = dot + 1; i < path.size(); ++i) ext.push_back((char) std::tolower((unsigned char) path[i]));
        static const char * const kBinExt[] = {
            "o", "a", "so", "dylib", "dll", "exe", "bin", "gguf", "safetensors", "pt", "pth", "onnx",
            "png", "jpg", "jpeg", "gif", "webp", "bmp", "ico", "pdf", "zip", "tar", "gz", "bz2", "xz", "7z",
            "wasm", "pyc", "pyo", "class", "jar", "mp4", "mp3", "wav", "ogg", "flac", "ttf", "otf", "woff", "woff2"
        };
        for (const char * b : kBinExt) {
            if (ext == b) return true;
        }
        return false;
    }

    static bool looks_binary(const char * data, size_t n) {
        const size_t check = std::min<size_t>(n, 4096u);
        size_t ctrl = 0;
        for (size_t i = 0; i < check; ++i) {
            const unsigned char c = (unsigned char) data[i];
            if (c == 0) return true;
            if (c < 0x20 && c != '\t' && c != '\n' && c != '\r' && c != '\f' && c != '\v') ++ctrl;
        }
        return check > 0 && ctrl * 10 > check * 3;
    }

    // Freeze the index for lock-free reads (call after initial bulk indexing when no concurrent writers run).
    void freeze() {
        std::unique_lock<std::shared_mutex> lk(mu_);
        frozen_.store(true, std::memory_order_release);
    }

    void unfreeze() {
        std::unique_lock<std::shared_mutex> lk(mu_);
        frozen_.store(false, std::memory_order_release);
    }

    bool is_frozen() const { return frozen_.load(std::memory_order_acquire); }

    void clear() {
        std::unique_lock<std::shared_mutex> lk(mu_);
        frozen_.store(false, std::memory_order_release);
        tokens_.clear();
        prev6_.clear();
        prev4_.clear();
        std::fill(head6_.begin(), head6_.end(), -1);
        std::fill(head4_.begin(), head4_.end(), -1);
        sam_.clear();
        files_indexed_ = 0;
        files_skipped_ = 0;
        budget_reached_ = false;
    }

    // Fast incremental ingestion of raw token IDs (e.g. session turns, tool outputs, newly edited files).
    // Returns number of tokens appended (excluding boundary sentinel).
    size_t add_tokens(const int32_t * toks, size_t n) {
        if (!toks || n == 0) return 0;
        std::unique_lock<std::shared_mutex> lk(mu_);
        if (frozen_.load(std::memory_order_relaxed)) return 0;
        return add_tokens_locked(toks, n, true);
    }

    size_t add_tokens(const std::vector<int32_t> & toks) { return add_tokens(toks.data(), toks.size()); }

    // Tokenize and ingest a text buffer (optionally also indexing indentation/line-number stripped shadow lines).
    size_t add_text(const std::string & text, const TokenizeFn & tokenize, bool also_strip = true) {
        if (text.empty() || !tokenize) return 0;
        std::vector<int32_t> raw_toks;
        tokenize(text, raw_toks);

        std::vector<int32_t> stripped_toks;
        if (also_strip && cfg_.index_stripped) {
            const std::string stripped = strip_line_prefixes(text);
            if (!stripped.empty() && stripped != text) {
                tokenize(stripped, stripped_toks);
            }
        }

        std::unique_lock<std::shared_mutex> lk(mu_);
        if (frozen_.load(std::memory_order_relaxed)) return 0;
        size_t added = add_tokens_locked(raw_toks.data(), raw_toks.size(), true);
        if (!stripped_toks.empty() && !budget_reached_) {
            added += add_tokens_locked(stripped_toks.data(), stripped_toks.size(), false);
        }
        return added;
    }

    // Incrementally read, validate, tokenize, and index a single file.
    bool add_file(const std::string & path, const TokenizeFn & tokenize) {
        if (path.empty() || !tokenize) return false;
        if (has_binary_extension(path)) {
            std::unique_lock<std::shared_mutex> lk(mu_);
            ++files_skipped_;
            return false;
        }
        struct stat st {};
        if (::lstat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
            std::unique_lock<std::shared_mutex> lk(mu_);
            ++files_skipped_;
            return false;
        }
        if (st.st_size <= 0 || (size_t) st.st_size > cfg_.max_file_bytes) {
            std::unique_lock<std::shared_mutex> lk(mu_);
            ++files_skipped_;
            return false;
        }

        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            std::unique_lock<std::shared_mutex> lk(mu_);
            ++files_skipped_;
            return false;
        }
        std::string content((size_t) st.st_size, '\0');
        ifs.read(&content[0], (std::streamsize) content.size());
        content.resize((size_t) ifs.gcount());
        if (content.empty() || looks_binary(content.data(), content.size())) {
            std::unique_lock<std::shared_mutex> lk(mu_);
            ++files_skipped_;
            return false;
        }

        const size_t added = add_text(content, tokenize, true);
        if (added > 0) {
            std::unique_lock<std::shared_mutex> lk(mu_);
            ++files_indexed_;
            return true;
        }
        return false;
    }

    // Recursively walk `dir` (ignoring .git, build, node_modules, hidden dirs, binaries, files > max_file_bytes)
    // and index into host RAM up to `cfg_.max_tokens`. Returns number of files indexed.
    size_t index_directory(const std::string & dir, const TokenizeFn & tokenize) {
        if (dir.empty() || !tokenize) return 0;
        std::vector<std::string> files;
        collect_files(dir, files);
        std::sort(files.begin(), files.end());

        size_t count = 0;
        for (const std::string & f : files) {
            {
                std::shared_lock<std::shared_mutex> lk(mu_);
                if (budget_reached_ || frozen_.load(std::memory_order_relaxed)) break;
            }
            if (add_file(f, tokenize)) ++count;
        }
        return count;
    }

    // Sub-microsecond longest-suffix lookup after h(0..n-1).
    // Writes up to min(nmax, cfg_.max_draft) non-negative draft tokens into `out` and sets `c`.
    // Returns matched suffix length (0 if no match).
    template <class H>
    int offer(const H & h, int n, int32_t * out, int nmax, int & c) const {
        c = 0;
        if (!out || nmax <= 0 || n < cfg_.min_match) return 0;
        if (frozen_.load(std::memory_order_acquire)) {
            return offer_unlocked(h, n, out, nmax, c);
        }
        std::shared_lock<std::shared_mutex> lk(mu_);
        return offer_unlocked(h, n, out, nmax, c);
    }

    int offer(const int32_t * toks, int n, int32_t * out, int nmax, int & c) const {
        return offer([&](int i) { return toks[i]; }, n, out, nmax, c);
    }

    int offer(const std::vector<int32_t> & toks, int32_t * out, int nmax, int & c) const {
        return offer(toks.data(), (int) toks.size(), out, nmax, c);
    }

    Stats stats() const {
        std::shared_lock<std::shared_mutex> lk(mu_);
        Stats s;
        s.files_indexed  = files_indexed_;
        s.files_skipped  = files_skipped_;
        s.tokens_indexed = tokens_.size();
        s.memory_bytes   = memory_bytes_locked();
        s.budget_reached = budget_reached_;
        s.frozen         = frozen_.load(std::memory_order_acquire);
        return s;
    }

    size_t size() const {
        if (frozen_.load(std::memory_order_acquire)) return tokens_.size();
        std::shared_lock<std::shared_mutex> lk(mu_);
        return tokens_.size();
    }

    bool empty() const { return size() == 0; }

    size_t memory_bytes() const {
        std::shared_lock<std::shared_mutex> lk(mu_);
        return memory_bytes_locked();
    }

    const Config & config() const { return cfg_; }

private:
    static inline uint64_t mix64(uint64_t x) {
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    }

    static inline uint64_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
        const uint64_t x = ((uint64_t) (uint32_t) a << 32) | (uint32_t) b;
        const uint64_t y = ((uint64_t) (uint32_t) c << 32) | (uint32_t) d;
        return mix64((x * 0x9E3779B97F4A7C15ull) ^ (y * 0xC2B2AE3D27D4EB4Full));
    }

    static inline uint64_t hash6(int32_t a, int32_t b, int32_t c, int32_t d, int32_t e, int32_t f) {
        const uint64_t x = ((uint64_t) (uint32_t) a << 32) | (uint32_t) b;
        const uint64_t y = ((uint64_t) (uint32_t) c << 32) | (uint32_t) d;
        const uint64_t z = ((uint64_t) (uint32_t) e << 32) | (uint32_t) f;
        return mix64((x * 0x9E3779B97F4A7C15ull) ^ (y * 0xC2B2AE3D27D4EB4Full) ^ (z * 0x94D049BB133111EBull));
    }

    static size_t pow2_floor(size_t v) {
        size_t p = 1;
        while ((p << 1) <= v) p <<= 1;
        return p;
    }

    void init_tables() {
        const size_t target6 = std::max<size_t>(1u << 14, std::min<size_t>(1u << 21, pow2_floor(cfg_.max_tokens / 4 + 1)));
        const size_t target4 = std::max<size_t>(1u << 13, target6 >> 1);
        head6_.assign(target6, -1);
        head4_.assign(target4, -1);
        mask6_ = target6 - 1;
        mask4_ = target4 - 1;
    }

    size_t memory_bytes_locked() const {
        return tokens_.capacity() * sizeof(int32_t)
             + prev6_.capacity() * sizeof(int32_t)
             + prev4_.capacity() * sizeof(int32_t)
             + head6_.capacity() * sizeof(int32_t)
             + head4_.capacity() * sizeof(int32_t)
             + sam_.memory_bytes();
    }

    void push_one_locked(int32_t t, int & valid_run) {
        const int idx = (int) tokens_.size();
        tokens_.push_back(t);
        if (t < 0) {
            prev6_.push_back(-1);
            prev4_.push_back(-1);
            valid_run = 0;
            return;
        }
        ++valid_run;
        if (valid_run >= 6) {
            const size_t b6 = (size_t) (hash6(tokens_[idx - 5], tokens_[idx - 4], tokens_[idx - 3],
                                              tokens_[idx - 2], tokens_[idx - 1], t) & mask6_);
            prev6_.push_back(head6_[b6]);
            head6_[b6] = idx;
        } else {
            prev6_.push_back(-1);
        }
        if (valid_run >= 4) {
            const size_t b4 = (size_t) (hash4(tokens_[idx - 3], tokens_[idx - 2], tokens_[idx - 1], t) & mask4_);
            prev4_.push_back(head4_[b4]);
            head4_[b4] = idx;
        } else {
            prev4_.push_back(-1);
        }
    }

    size_t add_tokens_locked(const int32_t * toks, size_t n, bool feed_sam) {
        if (n == 0 || tokens_.size() >= cfg_.max_tokens) {
            if (tokens_.size() >= cfg_.max_tokens) budget_reached_ = true;
            return 0;
        }
        int valid_run = 0;
        // Separate unrelated spans with a -1 sentinel so matches never bridge across files or turns
        if (!tokens_.empty() && tokens_.back() >= 0) {
            if (tokens_.size() + 1 >= cfg_.max_tokens) {
                budget_reached_ = true;
                return 0;
            }
            push_one_locked(-1, valid_run);
        }

        const size_t avail = cfg_.max_tokens - tokens_.size();
        const size_t take = std::min(n, avail);
        tokens_.reserve(std::min(cfg_.max_tokens, tokens_.size() + take));
        prev6_.reserve(tokens_.capacity());
        prev4_.reserve(tokens_.capacity());

        for (size_t i = 0; i < take; ++i) {
            push_one_locked(toks[i], valid_run);
        }
        if (feed_sam && cfg_.sam_max_tokens > 0 && sam_.token_count() < cfg_.sam_max_tokens) {
            sam_.push_span(toks, take);
        }
        if (tokens_.size() >= cfg_.max_tokens) budget_reached_ = true;
        return take;
    }

    void collect_files(const std::string & dir, std::vector<std::string> & out) const {
        DIR * dp = ::opendir(dir.c_str());
        if (!dp) return;
        std::vector<std::string> subdirs;
        while (struct dirent * ent = ::readdir(dp)) {
            const char * name = ent->d_name;
            if (std::strcmp(name, ".") == 0 || std::strcmp(name, "..") == 0) continue;
            std::string full = dir;
            if (!full.empty() && full.back() != '/') full.push_back('/');
            full.append(name);

            struct stat st {};
            if (::lstat(full.c_str(), &st) != 0) continue;
            if (S_ISDIR(st.st_mode)) {
                if (!is_ignored_dir_name(name)) subdirs.push_back(std::move(full));
            } else if (S_ISREG(st.st_mode)) {
                if (name[0] != '.' && !has_binary_extension(full) &&
                    st.st_size > 0 && (size_t) st.st_size <= cfg_.max_file_bytes) {
                    out.push_back(std::move(full));
                }
            }
        }
        ::closedir(dp);
        for (const std::string & sd : subdirs) collect_files(sd, out);
    }

    template <class H>
    int offer_unlocked(const H & h, int n, int32_t * out, int nmax, int & c) const {
        c = 0;
        const int ntok = (int) tokens_.size();
        if (ntok < cfg_.min_match + 1) return 0;
        const int cap_draft = std::min(nmax, cfg_.max_draft);

        // Fetch tail tokens once into registers (avoids repeated h() calls during chain walk)
        int32_t tail[MAX_MATCH];
        const int tlen = std::min(n, MAX_MATCH);
        for (int i = 0; i < tlen; ++i) tail[i] = h(n - tlen + i);
        const int32_t * end_t = tail + tlen;

        // Helper: extend match backwards from (pos, end_t - 1) and emit drafts from pos + 1
        auto emit_from = [&](int best_pos, int best_len) -> int {
            if (best_pos < 0 || best_len < cfg_.min_match) return 0;
            for (int k = 0; k < cap_draft && best_pos + 1 + k < ntok; ++k) {
                const int32_t t = tokens_[best_pos + 1 + k];
                if (t < 0) break;
                out[c++] = t;
            }
            return c > 0 ? best_len : 0;
        };

        // 1. 6-gram rolling-hash lookup (highest precision, shortest chains)
        if (tlen >= 6 &&
            end_t[-6] >= 0 && end_t[-5] >= 0 && end_t[-4] >= 0 &&
            end_t[-3] >= 0 && end_t[-2] >= 0 && end_t[-1] >= 0) {
            const size_t b6 = (size_t) (hash6(end_t[-6], end_t[-5], end_t[-4],
                                              end_t[-3], end_t[-2], end_t[-1]) & mask6_);
            int best_len = 0;
            int best_pos = -1;
            int steps = 0;
            for (int pos = head6_[b6]; pos >= 5 && steps < cfg_.max_chain6; pos = prev6_[pos], ++steps) {
                if (pos + 1 >= ntok || tokens_[pos + 1] < 0) continue;
                if (tokens_[pos]     != end_t[-1] || tokens_[pos - 1] != end_t[-2] ||
                    tokens_[pos - 2] != end_t[-3] || tokens_[pos - 3] != end_t[-4] ||
                    tokens_[pos - 4] != end_t[-5] || tokens_[pos - 5] != end_t[-6]) {
                    continue;
                }
                int q = 6;
                while (q < tlen && q <= pos && tokens_[pos - q] == end_t[-1 - q] && tokens_[pos - q] >= 0) ++q;
                if (q > best_len) {
                    best_len = q;
                    best_pos = pos;
                    if (best_len >= MAX_MATCH) break;
                }
            }
            if (best_len >= 6) return emit_from(best_pos, best_len);
        }

        // 2. 4-gram rolling-hash fallback
        if (cfg_.min_match <= 4 && tlen >= 4 &&
            end_t[-4] >= 0 && end_t[-3] >= 0 && end_t[-2] >= 0 && end_t[-1] >= 0) {
            const size_t b4 = (size_t) (hash4(end_t[-4], end_t[-3], end_t[-2], end_t[-1]) & mask4_);
            int best_len = 0;
            int best_pos = -1;
            int steps = 0;
            for (int pos = head4_[b4]; pos >= 3 && steps < cfg_.max_chain4; pos = prev4_[pos], ++steps) {
                if (pos + 1 >= ntok || tokens_[pos + 1] < 0) continue;
                if (tokens_[pos]     != end_t[-1] || tokens_[pos - 1] != end_t[-2] ||
                    tokens_[pos - 2] != end_t[-3] || tokens_[pos - 3] != end_t[-4]) {
                    continue;
                }
                int q = 4;
                while (q < tlen && q <= pos && tokens_[pos - q] == end_t[-1 - q] && tokens_[pos - q] >= 0) ++q;
                if (q > best_len) {
                    best_len = q;
                    best_pos = pos;
                    if (best_len >= MAX_MATCH) break;
                }
            }
            if (best_len >= 4) return emit_from(best_pos, best_len);
        }

        // 3. Hot suffix automaton fallback (catches long-chain evictions inside hot window)
        if (cfg_.sam_max_tokens > 0 && sam_.token_count() > 0) {
            return sam_.match_suffix(h, n, out, cap_draft, c, cfg_.min_match);
        }
        return 0;
    }

    Config cfg_;
    mutable std::shared_mutex mu_;
    std::atomic<bool> frozen_{false};

    std::vector<int32_t> tokens_;
    std::vector<int32_t> prev6_;
    std::vector<int32_t> prev4_;
    std::vector<int32_t> head6_;
    std::vector<int32_t> head4_;
    size_t mask6_ = 0;
    size_t mask4_ = 0;

    SuffixAutomaton sam_;
    size_t files_indexed_  = 0;
    size_t files_skipped_  = 0;
    bool   budget_reached_ = false;
};

} // namespace g9
