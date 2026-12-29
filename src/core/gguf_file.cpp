#include "gguf_file.h"
#include "gguf.h"

#include <algorithm>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <stdexcept>
#include <sstream>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <unordered_set>

namespace g9 {

const char * type_name(ggml_type t) { return ggml_type_name(t); }

bool load_checks() {
    static const bool on = !getenv("G9_LOAD_CHECK") || atoi(getenv("G9_LOAD_CHECK")) != 0;
    return on;
}

int blk_index(const std::string & n) {
    if (n.rfind("blk.", 0) != 0) return -1;
    size_t i = 4;
    int64_t v = 0;
    while (i < n.size() && n[i] >= '0' && n[i] <= '9' && v < 100000000) v = v * 10 + (n[i++] - '0');
    if (i == 4 || i >= n.size() || n[i] != '.' || v >= 100000000) return -1;
    return (int) v;
}

GGUFFile::~GGUFFile() {
    if (map_ && size_) munmap((void *) map_, size_);
    if (fd_ >= 0) close(fd_);
    if (g_) gguf_free(g_);
    if (meta_) ggml_free(meta_);
    for (auto & e : extra_) {
        if (e.map && e.size) munmap((void *) e.map, e.size);
        if (e.fd >= 0) close(e.fd);
        if (e.g) gguf_free(e.g);
        if (e.meta) ggml_free(e.meta);
    }
}

static const uint8_t * map_file(const std::string & path, int & fd, size_t & size) {
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("gguf: cannot open " + path);
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); fd = -1; throw std::runtime_error("gguf: cannot stat " + path); }
    size = (size_t) st.st_size;
    static const uint8_t empty[1] = {0};
    void * m = size ? mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0) : (void *) empty;
    if (size && m == MAP_FAILED) { close(fd); fd = -1; throw std::runtime_error("gguf: mmap failed " + path); }
    return (const uint8_t *) m;
}

// ---- the common validation walk (BL-15 byte ranges, BL-18 raw names, BL-21 raw type tags) ----

const char * gguf_scan_version() { return "ruby-ggufscan/1"; }

// the largest gap between two tensors the walk inspects byte by byte: an alignment gap is at most alignment - 1 bytes,
// and anything much larger means the walk has lost its place, so it stops rather than reads the file
static const size_t GGUF_GAP_SCAN_MAX = 1u << 20;

static std::string esc(const char * s, size_t n) {
    std::string r;
    for (size_t i = 0; i < n; ++i) {
        const unsigned char c = (unsigned char) s[i];
        if (c >= 0x20 && c < 0x7f && c != '\\') r += (char) c;
        else { char b[8]; snprintf(b, sizeof b, "\\x%02x", c); r += b; }
    }
    return r;
}

std::string GgufWalk::reasons() const {
    std::string r;
    for (auto & f : findings) { r += (r.empty() ? "" : " | ") + f; if (r.size() > 4000) { r += " ..."; break; } }
    return r;
}

// the byte size of each GGUF value type; STRING and ARRAY carry their own length
static const size_t GGUF_VAL_SIZE[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
namespace {
struct Cur {
    const uint8_t * p; size_t n; size_t at = 0; bool short_ = false;
    size_t left() const { return at <= n ? n - at : 0; }
    const uint8_t * raw(size_t k) {
        if (k > left()) { short_ = true; return nullptr; }
        const uint8_t * r = p + at; at += k; return r;
    }
    template <class T> T num() {
        const uint8_t * b = raw(sizeof(T));
        if (!b) return T();
        T v;
        memcpy(&v, b, sizeof v);   // the file is little-endian; the vendored reader assumes the same
        return v;
    }
};

bool align_up(size_t v, size_t a, size_t & out) {
    if (a == 0 || v > SIZE_MAX - (a - 1)) return false;
    out = (v + a - 1) / a * a;
    return true;
}
} // namespace

static const struct { const char * name; const char * magic; size_t len; } PAYLOAD_SIGS[] = {
    {"DOS/PE header",      "MZ",           2}, {"ELF header",   "\x7f" "ELF",  4},
    {"Mach-O fat binary",  "\xca\xfe\xba\xbe", 4}, {"Mach-O 64-bit", "\xcf\xfa\xed\xfe", 4},
    {"gzip member",        "\x1f\x8b",     2}, {"zip archive",  "PK\x03\x04", 4},
    {"7-Zip archive",      "7z\xbc\xaf\x27\x1c", 6}, {"rar archive", "Rar!\x1a\x07", 6},
    {"xz member",          "\xfd" "7zXZ\x00", 6}, {"bzip2 stream", "BZh",        3},
    {"zstd frame",         "\x28\xb5\x2f\xfd", 4}, {"PDF file",   "%PDF",       4},
    {"RPM package",        "\xed\xab\xee\xdb", 4}, {"ar archive", "!<arch>",    7},
    {"script shebang",     "#!",           2},
};

std::string gguf_classify(const uint8_t * p, size_t n) {
    if (!p || !n) return "empty region";
    std::string sig;
    for (auto & s : PAYLOAD_SIGS)
        if (n >= s.len && memcmp(p, s.magic, s.len) == 0) { sig = s.name; break; }
    const size_t m = n < (1u << 20) ? n : (size_t) (1u << 20);   // one MiB is enough for the entropy and the count
    size_t hist[256] = {0}, nz = 0;
    for (size_t i = 0; i < m; ++i) { hist[p[i]]++; if (p[i]) nz++; }
    double ent = 0;
    for (size_t i = 0; i < 256; ++i)
        if (hist[i]) { const double q = (double) hist[i] / (double) m; ent -= q * log2(q); }
    char buf[256];
    snprintf(buf, sizeof buf, "%s: %.2f bits/byte, %zu non-zero byte%s over the first %zu of %zu",
             sig.empty() ? "no known file signature" : ("signature " + sig).c_str(), ent, nz, nz == 1 ? "" : "s", m, n);
    return buf;
}

GgufWalk gguf_walk(const std::string & path, const uint8_t * p, size_t n) {
    GgufWalk w;
    w.path = path; w.bytes = n; w.readable = p != nullptr;
    auto bad = [&](const char * cls, const std::string & why) { w.findings.push_back(std::string(cls) + ": " + why); };
    auto num = [](uint64_t v) { return std::to_string(v); };
    if (!w.readable) { bad("format", "the file could not be read"); return w; }

    Cur c{p, n};
    const uint8_t * magic = c.raw(4);
    if (!magic || memcmp(magic, GGUF_MAGIC, 4) != 0)
        { bad("format", "no \"GGUF\" magic at offset 0" + (n ? std::string() : std::string(": the file is empty"))); return w; }
    w.version = c.num<uint32_t>();
    if (w.version != 2 && w.version != 3) {
        bad("format", "GGUF version " + num(w.version) + " is not a version this engine reads"); return w;
    }
    const int64_t nt = c.num<int64_t>(), nk = c.num<int64_t>();
    if (c.short_) { bad("format", "the header ends before its counts"); return w; }
    if (nt < 0 || nk < 0) {
        bad("format", "the header states a negative count (" + num((uint64_t) nt) + " tensors, " + num((uint64_t) nk) + " key-value pairs)");
        return w;
    }
    w.n_tensors = (uint64_t) nt; w.n_kv = (uint64_t) nk;
    // a 24-byte tensor entry and a 13-byte key-value entry are the smallest each can be
    if (w.n_tensors > c.left() / 24 || w.n_kv > c.left() / 13) {
        bad("format", "the header states " + num(w.n_tensors) + " tensors and " + num(w.n_kv) +
                      " key-value pairs, which does not fit in the " + num(c.left()) + " bytes that follow it");
        return w;
    }

    std::unordered_set<std::string> keys;
    size_t alignment = GGUF_DEFAULT_ALIGNMENT;
    bool align_seen = false;
    for (uint64_t i = 0; i < w.n_kv; ++i) {
        const size_t at = c.at;
        const uint64_t kl = c.num<uint64_t>();
        const uint8_t * kb = kl <= c.left() ? c.raw((size_t) kl) : nullptr;
        if (!kb) {
            bad("format", "key-value pair " + num(i) + " at offset " + num(at) + " states a key length of " + num(kl) +
                          " bytes, which does not fit in the " + num(c.left()) + " bytes that follow it");
            return w;
        }
        if (kl == 0) bad("format", "key-value pair " + num(i) + " at offset " + num(at) + " has an empty key");
        else if (memchr(kb, 0, (size_t) kl))
            bad("format", "the key of key-value pair " + num(i) + " at offset " + num(at) +
                          " holds an embedded NUL byte: \"" + esc((const char *) kb, (size_t) kl) +
                          "\": every lookup in this engine sees only the bytes before the NUL");
        const std::string key((const char *) kb, (size_t) kl);
        if (!key.empty() && !keys.insert(key).second)
            bad("format", "duplicate key \"" + key + "\" at offset " + num(at));

        uint32_t tag = c.num<uint32_t>();
        bool is_arr = false; uint64_t cnt = 1;
        if (tag == GGUF_TYPE_ARRAY) { is_arr = true; tag = c.num<uint32_t>(); cnt = c.num<uint64_t>(); }
        const std::string kn = key.empty() ? "key-value pair " + num(i) : "key \"" + key + "\"";
        if (tag >= GGUF_TYPE_COUNT) {
            bad("format", kn + " at offset " + num(at) + " states GGUF type tag " + num(tag) +
                          ", outside [0, " + num(GGUF_TYPE_COUNT) + "): a value of that type has no size, so it cannot "
                          "be converted and no later entry in the section can be located");
            return w;
        }
        if (is_arr && tag == GGUF_TYPE_ARRAY) {
            bad("format", kn + " at offset " + num(at) + " is an array of arrays: GGUF has no such value and this engine reads none");
            return w;
        }
        const size_t elem = tag == GGUF_TYPE_STRING ? 8 : GGUF_VAL_SIZE[tag];
        if (cnt > c.left() / (elem ? elem : 1)) {
            bad("format", kn + " states " + num(cnt) + " array entries of type " + gguf_type_name((gguf_type) tag) +
                          ", which does not fit in the " + num(c.left()) + " bytes that follow it");
            return w;
        }
        const bool is_tmpl = key.size() >= 23 && key.rfind("tokenizer.chat_template", 0) == 0 && (key.size() == 23 || key[23] == '.');
        if (tag == GGUF_TYPE_STRING) {
            if (!is_arr && key == GGUF_KEY_GENERAL_ALIGNMENT)
                bad("format", "key \"" GGUF_KEY_GENERAL_ALIGNMENT "\" must be a uint32 but is a string");
            for (uint64_t j = 0; j < cnt; ++j) {
                const uint64_t sl = c.num<uint64_t>();
                const uint8_t * sb = sl <= c.left() ? c.raw((size_t) sl) : nullptr;
                if (!sb) { bad("format", "entry " + num(j) + " of the string value of " + kn + " runs past the end of the file"); return w; }
                if (!is_arr && is_tmpl) w.tmpl.push_back({key, c.at - (size_t) sl, (size_t) sl});
            }
            if (is_arr && is_tmpl)
                bad("policy", kn + " is an array of " + num(cnt) + " strings: this engine reads one string template, so none of them is used");
        } else {
            const size_t need = elem * (size_t) cnt;
            const uint8_t * vb = need <= c.left() ? c.raw(need) : nullptr;
            if (!vb) { bad("format", "the value of " + kn + " runs past the end of the file"); return w; }
            for (size_t j = 0; j < need; ++j)
                if (tag == GGUF_TYPE_BOOL && vb[j] > 1) {
                    bad("policy", kn + " holds a boolean byte of " + num((uint64_t) vb[j]) + " at offset " +
                        num(c.at - need + j) + ": the format writes 0 or 1");
                    break;
                }
            if (!is_arr && key == GGUF_KEY_GENERAL_ALIGNMENT) {
                align_seen = true; uint32_t a; memcpy(&a, vb, 4); alignment = a;
            } else if (key == GGUF_KEY_GENERAL_ALIGNMENT)
                bad("format", "key \"" GGUF_KEY_GENERAL_ALIGNMENT "\" must be a uint32 but is an array of " + std::string(gguf_type_name((gguf_type) tag)));
        }
        if (c.short_) { bad("format", "the key-value section ends in the middle of an entry"); return w; }
    }
    w.kv_end = c.at;
    w.alignment = alignment;
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        bad("format", "general.alignment is " + num(alignment) + ", not a power of two: the byte ranges cannot be computed");
        return w;
    }
    if (alignment < 8 && align_seen)
        bad("policy", "general.alignment is " + num(alignment) + ", below the multiple of 8 the format requires");

    std::unordered_set<std::string> names;
    uint64_t packed = 0;
    for (uint64_t i = 0; i < w.n_tensors; ++i) {
        const size_t at = c.at;
        GgufWalk::Tensor t;
        const uint64_t nl = c.num<uint64_t>();
        const uint8_t * nb = nl <= c.left() ? c.raw((size_t) nl) : nullptr;
        if (!nb) { bad("format", "the name of tensor " + num(i) + " runs past the end of the file"); return w; }
        t.name.assign((const char *) nb, (size_t) nl);
        if (nl == 0) bad("policy", "tensor " + num(i) + " at offset " + num(at) + " has an empty name");
        else if (nl >= GGML_MAX_NAME)
            bad("format", "the name of tensor " + num(i) + " at offset " + num(at) + " is " + num(nl) +
                          " bytes, at least the limit of " + num(GGML_MAX_NAME));
        if (memchr(nb, 0, (size_t) nl))
            bad("format", "the name of tensor " + num(i) + " at offset " + num(at) +
                          " holds an embedded NUL byte: \"" + esc((const char *) nb, (size_t) nl) + "\"");
        if (!t.name.empty() && !names.insert(t.name).second)
            bad("format", "duplicate tensor name \"" + t.name + "\" at offset " + num(at));

        const uint32_t nd = c.num<uint32_t>();
        if (c.short_ || nd > GGML_MAX_DIMS) {
            bad("format", "tensor \"" + t.name + "\" states " + num(nd) + " dimensions; at most " + num(GGML_MAX_DIMS));
            return w;
        }
        t.n_dims = (int) nd;
        for (uint32_t j = 0; j < GGML_MAX_DIMS; ++j) {
            t.ne[j] = 1;
            if (j < nd) t.ne[j] = c.num<int64_t>();
            if (c.short_) { bad("format", "the shape of tensor \"" + t.name + "\" runs past the end of the file"); return w; }
            if (j < nd && t.ne[j] < 0) {
                bad("format", "tensor \"" + t.name + "\" dimension " + num(j) + " states " + num((uint64_t) t.ne[j]) + " elements");
                return w;
            }
        }
        const int64_t rt = (int64_t) (int32_t) c.num<uint32_t>();
        if (c.short_) { bad("format", "the type of tensor \"" + t.name + "\" runs past the end of the file"); return w; }
        t.type = rt;
        if (rt < 0 || rt >= GGML_TYPE_COUNT) {
            bad("format", "tensor \"" + t.name + "\" states ggml type id " + num((uint64_t) rt) +
                          ", outside [0, " + num(GGML_TYPE_COUNT) + "): that type has no block size in ggml, so the "
                          "file's declared end cannot be computed and the scan cannot be complete");
            return w;
        }
        const size_t tsz = ggml_type_size((ggml_type) rt);
        const int64_t blck = ggml_blck_size((ggml_type) rt);
        if (tsz == 0 || blck <= 0) {
            bad("format", "tensor \"" + t.name + "\" has ggml type " + num((uint64_t) rt) + " (" + ggml_type_name((ggml_type) rt) +
                          ") with no byte ratio in the vendored ggml table");
            return w;
        }
        if (t.ne[0] % blck != 0) {
            bad("format", "tensor \"" + t.name + "\" of type " + ggml_type_name((ggml_type) rt) + " has " +
                          num((uint64_t) t.ne[0]) + " elements per row, not a multiple of its block size " + num((uint64_t) blck));
            return w;
        }
        uint64_t nbytes = (uint64_t) (t.ne[0] / blck) * (uint64_t) tsz;
        for (int j = 1; j < GGML_MAX_DIMS; ++j) {
            const uint64_t d = (uint64_t) t.ne[j];
            if (d && nbytes > UINT64_MAX / d) {
                bad("format", "tensor \"" + t.name + "\" shape (" + num((uint64_t) t.ne[0]) + ", " + num((uint64_t) t.ne[1]) +
                              ", " + num((uint64_t) t.ne[2]) + ", " + num((uint64_t) t.ne[3]) + ") has no byte size");
                return w;
            }
            nbytes *= d;
        }
        t.nbytes = nbytes;

        t.off = c.num<uint64_t>();
        if (c.short_) { bad("format", "the data offset of tensor \"" + t.name + "\" runs past the end of the file"); return w; }
        if (t.off % alignment != 0)
            bad("format", "tensor \"" + t.name + "\" starts at " + num(t.off) + ", not a multiple of the alignment " + num(alignment));
        if (t.off != packed)
            bad("format", "tensor \"" + t.name + "\" starts at " + num(t.off) + " but the entries before it end at " +
                          num(packed) + ": the data section is not the one the tensor table describes");
        size_t padded;
        if (nbytes > UINT64_MAX - (alignment - 1) || !align_up((size_t) nbytes, alignment, padded) ||
            packed > UINT64_MAX - padded) {
            bad("format", "the aligned range of tensor \"" + t.name + "\" (" + num(nbytes) + " bytes at " + num(alignment) +
                          "-byte alignment) has no size");
            return w;
        }
        packed += padded;
        w.ts.push_back(t);
    }
    if (c.short_) { bad("format", "the tensor-info section ends in the middle of an entry"); return w; }
    w.tinfo_end = c.at;

    size_t data_start;
    if (!align_up(w.tinfo_end, alignment, data_start)) {
        bad("format", "the end of the tensor-info section (" + num(w.tinfo_end) + ") has no aligned address");
        return w;
    }
    // no tensors (the first file of a split model, a vocabulary on its own): nothing needs the padding, and writers leave it out
    w.data_start = w.n_tensors == 0 ? std::min(data_start, n) : data_start;
    for (size_t o = w.tinfo_end; o < w.data_start && o < n; ++o) if (p[o]) w.nonzero_pad++;
    if (w.nonzero_pad)
        bad("format", num(w.nonzero_pad) + " non-zero byte" + (w.nonzero_pad == 1 ? "" : "s") +
                      " between the tensor table (ends at " + num(w.tinfo_end) + ") and the data section (starts at " +
                      num(w.data_start) + "): the format writes 0x00 padding");

    size_t covered = w.data_start, end = w.data_start;
    for (auto & t : w.ts) {
        if (t.off > UINT64_MAX - w.data_start || (size_t) t.off + t.nbytes > SIZE_MAX - w.data_start) {
            bad("format", "tensor \"" + t.name + "\" at offset " + num(t.off) + " has no address in this file"); continue;
        }
        const size_t start = w.data_start + (size_t) t.off, stop = start + (size_t) t.nbytes;
        if (stop > n)
            bad("format", "tensor \"" + t.name + "\" runs from " + num(start) + " to " + num(stop) +
                          " but the file ends at " + num(n));
        const size_t gap = start > covered ? start - covered : 0;
        if (gap > GGUF_GAP_SCAN_MAX) {
            bad("format", "a gap of " + num(gap) + " bytes at " + num(covered) + " before tensor \"" + t.name +
                          "\" is too large to inspect: the scan stops here and the file is not cleared");
            return w;
        }
        size_t nz = 0;
        for (size_t o = covered; o < start && o < n; ++o) if (p[o]) nz++;
        if (nz)
            bad("format", num(nz) + " non-zero byte" + (nz == 1 ? "" : "s") + " in the " + num(start - covered) +
                          "-byte padding before tensor \"" + t.name + "\" at " + num(covered) + ": the format writes 0x00");
        covered = stop > covered ? stop : covered;
        end = stop > end ? stop : end;
    }
    w.declared_end = end;
    if (end > w.bytes) {
        bad("format", "the file is " + num(end - w.bytes) + " bytes shorter than its own tensor table states"
                      " (largest stated end " + num(end) + ", file " + num(w.bytes) + ")");
        w.notes.push_back("note: the trailing-byte rule is not evaluated: the tensor table already states ranges outside the file");
        w.complete = true;
        return w;
    }
    w.trailing = (int64_t) (w.bytes - end);
    if ((uint64_t) w.trailing >= alignment) {
        bad("policy", num((uint64_t) w.trailing) + " bytes after the declared end (" + num(w.declared_end) +
                      "+ " + num((uint64_t) w.trailing) + ", alignment " + num(alignment) +
                      ") are in no range the tensor table states: no loader in this engine reads them");
        w.notes.push_back("note: the bytes after the declared end are " + gguf_classify(p + w.declared_end, (size_t) w.trailing));
    } else if (w.trailing > 0) {
        size_t nz = 0;
        for (size_t o = w.declared_end; o < w.bytes; ++o) if (p[o]) nz++;
        if (nz)
            bad("format", num(nz) + " non-zero byte" + (nz == 1 ? "" : "s") + " in the " + num((uint64_t) w.trailing) +
                          "-byte tail padding after the last tensor: the format writes 0x00");
    }
    if (w.trailing >= 0 && packed + w.data_start > w.bytes)
        w.notes.push_back("note: the last tensor's alignment padding is not in the file; only its stated range is read");
    w.complete = true;
    return w;
}

GgufWalk gguf_walk(const std::string & path) {
    GgufWalk w;
    w.path = path;
    int fd = -1;
    size_t size = 0;
    const uint8_t * m = nullptr;
    try {
        m = map_file(path, fd, size);
    } catch (const std::exception & e) {
        w.findings.push_back(std::string("format: ") + e.what());
        return w;
    }
    w = gguf_walk(path, m, size);
    if (size) munmap((void *) m, size);
    close(fd);
    return w;
}

// every finding but the local strict policy ones is refused wherever it is found; an incomplete walk is always refused
static void gguf_refuse(const GgufWalk & w) {
    for (auto & f : w.findings) {
        if (!load_checks() && f.rfind("policy: ", 0) == 0) {   // the 2.1.2 behaviour: reported, not refused
            fprintf(stderr, "gguf: %s (%s; G9_LOAD_CHECK=0)\n", f.c_str(), w.path.c_str());
            continue;
        }
        throw std::runtime_error("gguf: " + w.path + ": " + f);
    }
    if (!w.complete) throw std::runtime_error("gguf: " + w.path + ": the validation walk stopped early, so the file is not cleared");
}

void gguf_validate(const std::string & path) { gguf_refuse(gguf_walk(path)); }

GgufWalk GGUFFile::scan_check(const std::string & path, const uint8_t * p, size_t n) {
    GgufWalk w = gguf_walk(path, p, n);
    gguf_refuse(w);
    return w;
}

void GGUFFile::add_tensors(gguf_context * g, ggml_context * meta, size_t size, int file, const std::string & path, const GgufWalk & w) {
    const size_t data_off = gguf_get_data_offset(g);
    const int64_t n = gguf_get_n_tensors(g);
    if ((n > 0 && data_off != w.data_start) || n != (int64_t) w.ts.size())
        throw std::runtime_error("gguf: " + path + ": the GGUF parser and the validation walk disagree about the data section ("
                                 + std::to_string(data_off) + "/" + std::to_string(n) + " vs "
                                 + std::to_string(w.data_start) + "/" + std::to_string(w.ts.size()) + ")");
    tensors_.reserve(tensors_.size() + n);
    for (int64_t i = 0; i < n; ++i) {
        TensorInfo t;
        t.name = gguf_get_tensor_name(g, i);
        ggml_tensor * gt = ggml_get_tensor(meta, t.name.c_str());
        t.type = gt->type;
        t.n_dims = ggml_n_dims(gt);
        for (int d = 0; d < 4; ++d) t.ne[d] = gt->ne[d];
        t.offset = data_off + gguf_get_tensor_offset(g, i);
        t.nbytes = ggml_nbytes(gt);
        t.file = file;
        const GgufWalk::Tensor & x = w.ts[(size_t) i];
        if (x.name != t.name || (int64_t) t.type != x.type ||
            t.ne[0] != x.ne[0] || t.ne[1] != x.ne[1] || t.ne[2] != x.ne[2] || t.ne[3] != x.ne[3] ||
            t.offset != w.data_start + x.off || t.nbytes != x.nbytes)
            throw std::runtime_error("gguf: " + path + ": the GGUF parser and the validation walk disagree about tensor " + t.name +
                                     " (" + std::to_string(t.offset) + " + " + std::to_string(t.nbytes) + " vs " +
                                     std::to_string(w.data_start + x.off) + " + " + std::to_string(x.nbytes) + ")");
        if (t.offset > size || t.nbytes > size - t.offset) throw std::runtime_error("gguf: tensor past end of file: " + t.name + " in " + path);
        if (idx_.count(t.name)) throw std::runtime_error("gguf: tensor " + t.name + " twice (" + path + ")");
        idx_[t.name] = tensors_.size();
        tensors_.push_back(std::move(t));
    }
}

// The fused GDN head reads alpha and beta in one type. A file, or an adapter that changes one of them, can store the two apart:
// both are then loaded as fp32 rows.
void GGUFFile::pair_types() {
    for (auto & t : tensors_) {
        const size_t p = t.name.find("ssm_alpha.weight");
        if (p == std::string::npos) continue;
        auto it = idx_.find(t.name.substr(0, p) + "ssm_beta.weight");
        if (it == idx_.end()) continue;
        TensorInfo & b = tensors_[it->second];
        auto kind = [](ggml_type x) { return x == GGML_TYPE_Q8_0 ? 0 : x == GGML_TYPE_BF16 ? 1 : 2; };   // the rest is fp32 already
        t.f32 = b.f32 = kind(t.type) != kind(b.type);
    }
}

void GGUFFile::open(const std::string & path, bool alone) {
    path_ = path;
    map_ = map_file(path, fd_, size_);
    const GgufWalk w = scan_check(path, map_, size_);
    gguf_init_params ip = {/*no_alloc*/ true, &meta_};
    g_ = gguf_init_from_file(path.c_str(), ip);
    if (!g_) throw std::runtime_error("gguf: cannot read " + path);
    arch_ = get_str("general.architecture");
    add_tensors(g_, meta_, size_, 0, path, w);
    const int64_t ns = get_int("split.count", 1), no = get_int("split.no", 0);
    pair_types();
    if (ns <= 1 || alone) return;
    // <stem>-00001-of-0000N.gguf (llama.cpp llama_split_path): the others are <stem>-0000k-of-0000N.gguf
    char tail[32];
    snprintf(tail, sizeof tail, "-of-%05d.gguf", (int) ns);
    const size_t tl = strlen(tail);
    if (path.size() < tl + 6 || path.compare(path.size() - tl, tl, tail) != 0 || path[path.size() - tl - 6] != '-')
        throw std::runtime_error("gguf: " + path + " is part of a " + std::to_string(ns) + "-file model but not named <stem>-0000k" + tail);
    const size_t at = path.size() - tl - 5;   // the 5 digits of this file's number
    if (no != 0) {
        std::string first = path;
        first.replace(at, 5, "00001");
        throw std::runtime_error("gguf: " + path + " is file " + std::to_string(no + 1) + " of " + std::to_string(ns) + ": open " + first);
    }
    static const bool parts = !getenv("G9_GGUF_PARTS") || atoi(getenv("G9_GGUF_PARTS")) != 0;
    std::vector<std::string> gone;   // files not found (G9_GGUF_PARTS: decided after the others are read)
    for (int k = 2; k <= ns; ++k) {
        std::string p = path;
        p.replace(at, 5, std::to_string(100000 + k).substr(1));
        if (parts && access(p.c_str(), F_OK) != 0) { gone.push_back(p); continue; }
        Extra e;
        e.path = p;
        const std::string which = " (file " + std::to_string(k) + " of " + std::to_string(ns) + ")";
        try {
            e.map = map_file(p, e.fd, e.size);
            e.walk = scan_check(p, e.map, e.size);   // each shard is validated on its own bytes
        } catch (const std::exception & ex) { throw std::runtime_error(std::string(ex.what()) + which); }
        gguf_init_params ip2 = {/*no_alloc*/ true, &e.meta};
        e.g = gguf_init_from_file(p.c_str(), ip2);
        if (!e.g) throw std::runtime_error("gguf: cannot read " + p + which);
        extra_.push_back(e);
        extra_size_ += e.size;
        add_tensors(e.g, e.meta, e.size, (int) extra_.size(), p, extra_.back().walk);   // its place in extra_: a part before it can be missing
    }
    pair_types();
    if (gone.empty()) return;
    // only a Qwen4 n-gram table may be away from file 1 (the model looks for it: G9_PLE, QwenOptions::ple_path): exactly
    // one tensor missing by split.tensors.count, and no table among the tensors read
    const int64_t want = get_int("split.tensors.count", -1), miss = want - (int64_t) tensors_.size();
    std::string list;
    for (auto & g : gone) list += (list.empty() ? "" : ", ") + g;
    if (arch_ == "qwen4exp" && miss == 1 && !find("per_layer_token_embd.weight")) {
        missing_ = gone; n_missing_ = miss;
        fprintf(stderr, "gguf: %s not found: its one tensor is taken to be the Qwen4 n-gram table, looked for next (G9_PLE)\n", list.c_str());
        return;
    }
    throw std::runtime_error("gguf: cannot read " + list + ": " + path + " is file 1 of " + std::to_string(ns) +
                             " and the other files must be next to it (" + (want >= 0 ? std::to_string(miss) : std::string("some")) +
                             " tensors are in the missing files)" +
                             (arch_ == "qwen4exp" ? ". For a Qwen4 n-gram table kept elsewhere: G9_PLE=/path/to/table.gguf" : ""));
}

std::string GGUFFile::key_(const std::string & k) const { return (!k.empty() && k[0] == '.') ? arch_ + k : k; }

int64_t GGUFFile::id_(const std::string & k) const { return gguf_find_key(g_, key_(k).c_str()); }

bool GGUFFile::has(const std::string & key) const { return id_(key) >= 0; }

static double num_at(gguf_context * g, int64_t id, gguf_type t, size_t i, bool arr) {
    const void * p = arr ? gguf_get_arr_data(g, id) : nullptr;
    switch (t) {
        case GGUF_TYPE_UINT8:   return arr ? ((const uint8_t  *) p)[i] : gguf_get_val_u8 (g, id);
        case GGUF_TYPE_INT8:    return arr ? ((const int8_t   *) p)[i] : gguf_get_val_i8 (g, id);
        case GGUF_TYPE_UINT16:  return arr ? ((const uint16_t *) p)[i] : gguf_get_val_u16(g, id);
        case GGUF_TYPE_INT16:   return arr ? ((const int16_t  *) p)[i] : gguf_get_val_i16(g, id);
        case GGUF_TYPE_UINT32:  return arr ? ((const uint32_t *) p)[i] : gguf_get_val_u32(g, id);
        case GGUF_TYPE_INT32:   return arr ? ((const int32_t  *) p)[i] : gguf_get_val_i32(g, id);
        case GGUF_TYPE_UINT64:  return (double) (arr ? ((const uint64_t *) p)[i] : gguf_get_val_u64(g, id));
        case GGUF_TYPE_INT64:   return (double) (arr ? ((const int64_t  *) p)[i] : gguf_get_val_i64(g, id));
        case GGUF_TYPE_FLOAT32: return arr ? ((const float    *) p)[i] : gguf_get_val_f32(g, id);
        case GGUF_TYPE_FLOAT64: return arr ? ((const double   *) p)[i] : gguf_get_val_f64(g, id);
        case GGUF_TYPE_BOOL:    return arr ? (((const int8_t  *) p)[i] != 0) : gguf_get_val_bool(g, id);
        default: throw std::runtime_error("gguf: not a numeric value");
    }
}

static int64_t num_int_at(gguf_context * g, int64_t id, gguf_type t, size_t i, bool arr) {
    if (t == GGUF_TYPE_UINT64 && !arr) return (int64_t) gguf_get_val_u64(g, id);
    if (t == GGUF_TYPE_INT64 && !arr) return gguf_get_val_i64(g, id);
    if (t == GGUF_TYPE_UINT64) return (int64_t) ((const uint64_t *) gguf_get_arr_data(g, id))[i];
    if (t == GGUF_TYPE_INT64) return ((const int64_t *) gguf_get_arr_data(g, id))[i];
    return (int64_t) num_at(g, id, t, i, arr);
}

int64_t GGUFFile::get_int(const std::string & key) const {
    const int64_t id = id_(key);
    if (id < 0) throw std::runtime_error("gguf: missing key " + key_(key));
    gguf_type t = gguf_get_kv_type(g_, id);
    if (t == GGUF_TYPE_ARRAY) throw std::runtime_error("gguf: key is an array: " + key_(key));
    return num_int_at(g_, id, t, 0, false);
}

int64_t GGUFFile::get_int(const std::string & key, int64_t def) const { return has(key) ? get_int(key) : def; }

double GGUFFile::get_f(const std::string & key) const {
    const int64_t id = id_(key);
    if (id < 0) throw std::runtime_error("gguf: missing key " + key_(key));
    gguf_type t = gguf_get_kv_type(g_, id);
    if (t == GGUF_TYPE_ARRAY) throw std::runtime_error("gguf: key is an array: " + key_(key));
    return num_at(g_, id, t, 0, false);
}

double GGUFFile::get_f(const std::string & key, double def) const { return has(key) ? get_f(key) : def; }

std::string GGUFFile::get_str(const std::string & key, const std::string & def) const {
    const int64_t id = id_(key);
    if (id < 0) return def;
    if (gguf_get_kv_type(g_, id) != GGUF_TYPE_STRING) throw std::runtime_error("gguf: not a string: " + key_(key));
    return gguf_get_val_str(g_, id);
}

std::vector<int64_t> GGUFFile::get_int_arr(const std::string & key, size_t n) const {
    const int64_t id = id_(key);
    if (id < 0) throw std::runtime_error("gguf: missing key " + key_(key));
    gguf_type t = gguf_get_kv_type(g_, id);
    std::vector<int64_t> r;
    if (t == GGUF_TYPE_ARRAY) {
        gguf_type at = gguf_get_arr_type(g_, id);
        size_t m = gguf_get_arr_n(g_, id);
        for (size_t i = 0; i < m; ++i) r.push_back(num_int_at(g_, id, at, i, true));
        if (n && m != n) throw std::runtime_error("gguf: array " + key_(key) + " has " + std::to_string(m) + " entries, want " + std::to_string(n));
    } else {
        r.assign(n ? n : 1, num_int_at(g_, id, t, 0, false));
    }
    return r;
}

bool GGUFFile::is_array(const std::string & key) const {
    const int64_t id = id_(key);
    return id >= 0 && gguf_get_kv_type(g_, id) == GGUF_TYPE_ARRAY;
}

int64_t GGUFFile::arr_len(const std::string & key) const {
    const int64_t id = id_(key);
    if (id < 0 || gguf_get_kv_type(g_, id) != GGUF_TYPE_ARRAY) return -1;
    if (gguf_get_arr_type(g_, id) != GGUF_TYPE_STRING) throw std::runtime_error("gguf: array is not of strings: " + key_(key));
    return (int64_t) gguf_get_arr_n(g_, id);
}

std::vector<double> GGUFFile::get_f_arr(const std::string & key, size_t n) const {
    const int64_t id = id_(key);
    if (id < 0) throw std::runtime_error("gguf: missing key " + key_(key));
    gguf_type t = gguf_get_kv_type(g_, id);
    std::vector<double> r;
    if (t == GGUF_TYPE_ARRAY) {
        gguf_type at = gguf_get_arr_type(g_, id);
        size_t m = gguf_get_arr_n(g_, id);
        for (size_t i = 0; i < m; ++i) r.push_back(num_at(g_, id, at, i, true));
        if (n && m != n) throw std::runtime_error("gguf: array " + key_(key) + " wrong length");
    } else {
        r.assign(n ? n : 1, num_at(g_, id, t, 0, false));
    }
    return r;
}

std::vector<std::string> GGUFFile::keys() const {
    std::vector<std::string> r;
    for (int64_t i = 0; i < gguf_get_n_kv(g_); ++i) r.push_back(gguf_get_key(g_, i));
    return r;
}

std::string GGUFFile::describe(const std::string & key) const {
    const int64_t id = id_(key);
    if (id < 0) return "<missing>";
    gguf_type t = gguf_get_kv_type(g_, id);
    std::ostringstream o;
    if (t == GGUF_TYPE_STRING) {
        std::string s = gguf_get_val_str(g_, id);
        if (s.size() > 80) s = s.substr(0, 77) + "...";
        o << s;
    } else if (t == GGUF_TYPE_ARRAY) {
        gguf_type at = gguf_get_arr_type(g_, id);
        size_t m = gguf_get_arr_n(g_, id);
        o << "[" << m << "]";
        if (at != GGUF_TYPE_STRING && at != GGUF_TYPE_ARRAY) {
            o << " {";
            for (size_t i = 0; i < m && i < 12; ++i) o << (i ? "," : "") << num_at(g_, id, at, i, true);
            if (m > 12) o << ",...";
            o << "}";
        }
    } else {
        o << num_at(g_, id, t, 0, false);
    }
    return o.str();
}

const TensorInfo * GGUFFile::find(const std::string & name) const {
    auto it = idx_.find(name);
    return it == idx_.end() ? nullptr : &tensors_[it->second];
}

void GGUFFile::discard_pages(const TensorInfo & t) const {
    // MADV_DONTNEED would zero anonymous pages holding an adapter replacement.
    if (t.own) return;
    if (t.file < 0 || (size_t) t.file > extra_.size()) return;
    const size_t size = t.file ? extra_[t.file - 1].size : size_;
    if (t.offset > size || t.nbytes > size - t.offset) return;
    static const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) return;
    // The mapping starts on a page boundary. Leave both partial pages alone.
    const size_t skip = (page - t.offset % page) % page;
    if (skip >= t.nbytes) return;
    const size_t bytes = (t.nbytes - skip) / page * page;
    if (bytes) (void) madvise(const_cast<uint8_t *>(data(t)) + skip, bytes, MADV_DONTNEED);
}

void GGUFFile::replace(const std::string & name, ggml_type type, std::vector<uint8_t> && bytes) {
    auto it = idx_.find(name);
    if (it == idx_.end()) throw std::runtime_error("gguf: no tensor " + name);
    TensorInfo & t = tensors_[it->second];
    if (bytes.size() != ggml_row_size(type, t.ne[0]) * (size_t) t.nrows()) throw std::runtime_error("gguf: wrong size for " + name);
    std::vector<uint8_t> & v = own_[name];
    v = std::move(bytes);
    t.type = type;
    t.nbytes = v.size();
    t.own = v.data();
    if (name.find("ssm_alpha.weight") != std::string::npos || name.find("ssm_beta.weight") != std::string::npos) pair_types();
}

const TensorInfo & GGUFFile::at(const std::string & name) const {
    const TensorInfo * t = find(name);
    if (!t) {
        std::string why;
        for (auto & m : missing_) why += (why.empty() ? " (not found: " : ", ") + m;
        throw std::runtime_error("gguf: missing tensor " + name + " in " + path_ + (why.empty() ? "" : why + ")"));
    }
    return *t;
}

} // namespace g9
