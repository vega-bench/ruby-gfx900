// g9-ggufscan: the standalone scan of the common GGUF validation policy (ticket 11: BL-15 byte ranges, BL-16 template
// provenance, BL-18 raw names, BL-21 raw integer type tags). It reads the header, the key-value section, the tensor
// table and the padding between tensors. It never reads weight data. A template is digested from its raw bytes and
// parsed for structure: it is never rendered or executed, and its text is never copied into the report.
//
// usage: g9-ggufscan [OPTIONS] FILE...
//   --json            one JSON object per file (for the gate and for the per-file matrix)
//   --manifest FILE   compare every file against a provenance manifest (G9_PROVENANCE is honoured too)
//   --record FILE     write or refresh a v1 manifest row for every file scanned (the file is created if absent)
//   --approved FILE   acquisition record (repo, revision, path, bytes, sha256) to carry into a recorded row
//   --hash            read the whole file and report its sha256 (implied by --manifest and --record)
//   --quiet           verdict lines and the summary only
// exit: 0 only when every file scanned is clean and pinned to a matching manifest row; 1 otherwise; 2 for a usage or
//       manifest-format error (a scan that cannot be completed is never reported as clean).
#include "gguf_file.h"
#include "hash/hash.h"
#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "jinja/value.h"
#include "gguf.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <set>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace g9;

static const char * MANIFEST_MAGIC = "# ruby-provenance v1";
static const char * MANIFEST_COLS[] = {"repo", "revision", "path", "file", "bytes", "sha256", "shard_index", "shard_count",
                                       "n_tensors", "alignment", "tensors_end", "tensor_map_sha256", "template_key",
                                       "template_bytes", "template_sha256", "templates", "scan_version", "outcome",
                                       "reasons", "blessings"};

static bool VERBOSE = true;

// ---- small text helpers ----

static std::string jstr(const std::string & s) {
    std::string r = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') r += '\\', r += (char) c;
        else if (c == '\n') r += "\\n";
        else if (c == '\r') r += "\\r";
        else if (c == '\t') r += "\\t";
        else if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); r += b; }
        else r += (char) c;
    }
    return r + "\"";
}

static std::string lower(std::string s) { std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char) std::tolower(c); }); return s; }
static std::string one_line(std::string s) { for (auto & c : s) if (c == '\n' || c == '\r' || c == '\t') c = ' '; return s; }
static std::string field(std::string s) { for (auto & c : s) if (c == '\t' || c == '\n' || c == '\r') c = ' '; return s; }

// an integer key of any GGUF integer type: split.count and split.no are written differently by different writers
static long long kv_int(gguf_context * g, const char * key, long long def) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0) return def;
    switch (gguf_get_kv_type(g, id)) {
        case GGUF_TYPE_UINT8:   return gguf_get_val_u8(g, id);
        case GGUF_TYPE_INT8:    return gguf_get_val_i8(g, id);
        case GGUF_TYPE_UINT16:  return gguf_get_val_u16(g, id);
        case GGUF_TYPE_INT16:   return gguf_get_val_i16(g, id);
        case GGUF_TYPE_UINT32:  return (long long) gguf_get_val_u32(g, id);
        case GGUF_TYPE_INT32:   return gguf_get_val_i32(g, id);
        case GGUF_TYPE_UINT64:  return (long long) gguf_get_val_u64(g, id);
        case GGUF_TYPE_INT64:   return (long long) gguf_get_val_i64(g, id);
        case GGUF_TYPE_BOOL:    return gguf_get_val_bool(g, id) ? 1 : 0;
        default:                return def;
    }
}

// ---- the provenance manifest ----

struct Manifest {
    bool present = false;
    std::string path, why;                        // why it could not be used, when it cannot
    std::vector<std::string> cols;
    std::vector<std::map<std::string, std::string>> rows;   // column name -> value
    int dropped = 0;                              // lines that are not a complete row: counted, never ignored quietly
    bool ok() const { return why.empty(); }
};

static std::vector<std::string> split_semi(const std::string & s) {
    std::vector<std::string> r; size_t at = 0;
    while (true) {
        size_t q = s.find(';', at);
        std::string p = s.substr(at, q == std::string::npos ? std::string::npos : q - at);
        while (!p.empty() && p.front() == ' ') p.erase(p.begin());
        if (!p.empty()) r.push_back(p);
        if (q == std::string::npos) break;
        at = q + 1;
    }
    return r;
}

static std::vector<std::string> split_tabs(const std::string & s) {
    std::vector<std::string> r; size_t at = 0;
    while (true) {
        size_t t = s.find('\t', at);
        r.push_back(s.substr(at, t == std::string::npos ? std::string::npos : t - at));
        if (t == std::string::npos) break;
        at = t + 1;
    }
    return r;
}

// the manifest is versioned: a file whose first line is not this version is refused, never partly read
static Manifest read_manifest(const std::string & path) {
    Manifest m; m.path = path;
    FILE * f = fopen(path.c_str(), "r");
    if (!f) { m.why = "no manifest at " + path; return m; }
    m.present = true;
    char line[1 << 16];
    std::vector<std::string> hdr;
    bool have_hdr = false;
    while (fgets(line, sizeof line, f)) {
        std::string s = line;
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
        if (s.empty()) continue;
        if (!have_hdr) {
            if (s != MANIFEST_MAGIC) { m.why = std::string("is not a provenance manifest (first line \"") + s + "\", expected \"" + std::string(MANIFEST_MAGIC) + "\")"; fclose(f); return m; }
            if (!fgets(line, sizeof line, f)) { m.why = "has no column header"; fclose(f); return m; }
            std::string h = line;
            while (!h.empty() && (h.back() == '\n' || h.back() == '\r')) h.pop_back();
            hdr = split_tabs(h);
            for (auto & c : MANIFEST_COLS)
                if (std::find(hdr.begin(), hdr.end(), c) == hdr.end()) { m.why = "is missing the column " + std::string(c); fclose(f); return m; }
            m.cols = hdr; have_hdr = true;
            continue;
        }
        if (s[0] == '#') continue;
        std::vector<std::string> v = split_tabs(s);
        if (v.size() != m.cols.size()) { ++m.dropped; continue; }
        std::map<std::string, std::string> row;
        for (size_t i = 0; i < v.size(); ++i) row[m.cols[i]] = v[i];
        m.rows.push_back(std::move(row));
    }
    fclose(f);
    return m;
}

// approved.tsv: repo, revision, path, bytes, sha256. Its columns are not changed by this ticket, but a row that cannot
// be trusted is refused: a record the scanner cannot read in full is not a record.
struct Approved { std::vector<std::map<std::string, std::string>> rows; std::string why; };

static bool hex64(const std::string & s) {
    if (s.size() != 64) return false;
    for (char c : s)
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return false;
    return true;
}

static bool digits(const std::string & s) {
    if (s.empty()) return false;
    for (char c : s) if (c < '0' || c > '9') return false;
    return true;
}

static Approved read_approved(const std::string & path) {
    Approved a;
    FILE * f = fopen(path.c_str(), "r");
    if (!f) { a.why = "no acquisition record at " + path; return a; }
    char line[1 << 16];
    std::vector<std::string> hdr;
    bool have = false;
    int lineno = 0, unusable = 0;
    std::string first;
    std::map<std::string, int> seen_path;
    while (fgets(line, sizeof line, f)) {
        ++lineno;
        std::string s = line;
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
        if (s.empty() || s[0] == '#') continue;
        if (!have) { hdr = split_tabs(s); have = true; continue; }
        std::vector<std::string> v = split_tabs(s);
        std::string at = path + " line " + std::to_string(lineno);
        if (v.size() != hdr.size()) {
            if (!unusable) first = at + " has " + std::to_string(v.size()) + " columns, its header has " + std::to_string(hdr.size());
            ++unusable;
            continue;
        }
        std::map<std::string, std::string> row;
        for (size_t i = 0; i < v.size(); ++i) row[hdr[i]] = v[i];
        const std::string p = row.count("path") ? row.at("path") : "";
        const std::string b = row.count("bytes") ? row.at("bytes") : "";
        const std::string h = row.count("sha256") ? row.at("sha256") : "";
        if (p.empty()) {
            if (!unusable) first = at + " names no file";
            ++unusable;
        } else if (seen_path.count(p)) {
            if (!unusable) first = at + " names " + p + " again: the record already gave it on line " + std::to_string(seen_path.at(p));
            ++unusable;
        } else if (!digits(b)) {
            if (!unusable) first = at + " has a bytes column that is not a whole number: " + b.substr(0, 24);
            ++unusable;
        } else if (!hex64(h)) {
            if (!unusable) first = at + " has a sha256 that is not 64 hex digits: " + h.substr(0, 24);
            ++unusable;
        } else {
            seen_path[p] = lineno;
            a.rows.push_back(std::move(row));
            continue;
        }
    }
    fclose(f);
    if (unusable) a.why = "has " + std::to_string(unusable) + " unusable row(s)" + (first.empty() ? "" : ": " + first);
    else if (a.rows.empty()) a.why = "has no rows: " + path;
    return a;
}

// ---- template analysis: parse and structure only, never render ----

struct Tmpl {
    std::string key, sha;
    size_t bytes = 0;
    std::string parse;                       // "ok", or why this engine cannot parse it
    std::vector<std::string> filters, tests, macros, calls, reads, unsupported, signals, notes;
};

// the names this engine binds in the template's own namespace, plus the names the vendored jinja runtime binds itself
static const char * ENGINE_BINDS[] = {"messages", "tools", "bos_token", "eos_token", "add_generation_prompt", "true", "false",
                                      "none", "None", "True", "False", "loop", "self", "kwargs", "this", "preserve_thinking",
                                      "clear_thinking", "truncate_history_thinking", "drop_thinking", "reasoning_effort",
                                      "reasoning_strength"};

// builtins this engine registers but refuses to run. The name alone is not enough: the same name has a different
// answer per receiver type, and the receiver is only known statically when the operand is a literal.
struct Reject { const char * what; const char * on; const char * where; };
static const Reject REJECTS[] = {
    {"sum",     "array",  "common/jinja/value.cpp:1102-1103 registers array_sum_not_implemented and 1172 binds it to the array sum: the call throws NotImplemented"},
    {"join",    "string", "common/jinja/value.cpp:738-739 and 1071: the string join is registered and throws NotImplemented"},
    {"join",    "object", "common/jinja/value.cpp:1382-1383 and 1486: the object join is registered and throws NotImplemented"},
    {"escaped", "*",      "common/jinja/value.cpp:609: the test throws NotImplemented"},
    {"filter",  "*",      "common/jinja/value.cpp:613: the test throws NotImplemented"},
};

// names whose support depends on the receiver: reported as a note when the receiver cannot be resolved statically
static const char * RECEIVER_SPLIT[] = {"sum", "join"};

static const Reject * reject_for(const std::string & name, const std::string & receiver) {
    for (auto & r : REJECTS)
        if (name == r.what && (receiver == r.on || r.on == "*")) return &r;
    return nullptr;
}

static std::string receiver_of(const jinja::statement_ptr & s) {
    if (!s) return "unknown";
    if (dynamic_cast<const jinja::array_literal *>(s.get()) || dynamic_cast<const jinja::tuple_literal *>(s.get())) return "array";
    if (dynamic_cast<const jinja::string_literal *>(s.get())) return "string";
    if (dynamic_cast<const jinja::object_literal *>(s.get())) return "object";
    if (dynamic_cast<const jinja::integer_literal *>(s.get()) || dynamic_cast<const jinja::float_literal *>(s.get())) return "number";
    return "unknown";
}

static std::string name_of(const jinja::statement_ptr & s) {
    if (auto * id = dynamic_cast<const jinja::identifier *>(s.get())) return id->val;
    if (auto * ce = dynamic_cast<const jinja::call_expression *>(s.get()))
        if (auto * id = dynamic_cast<const jinja::identifier *>(ce->callee.get())) return id->val;
    if (auto * me = dynamic_cast<const jinja::member_expression *>(s.get())) return "<computed>";
    return "";
}

// split_into LINES: the vendored parser writes its own diagnostic to the log; keep each line as a note
static std::vector<std::string> split_lines(const std::string & s) {
    std::vector<std::string> r; size_t at = 0;
    while (at < s.size()) {
        size_t e = s.find('\n', at);
        std::string l = s.substr(at, e == std::string::npos ? std::string::npos : e - at);
        while (!l.empty() && (l.back() == '\r' || l.back() == ' ')) l.pop_back();
        if (!l.empty()) r.push_back(l);
        if (e == std::string::npos) break;
        at = e + 1;
    }
    return r;
}

struct TmplScan {
    jinja::context ctx;
    std::string label;
    Tmpl * out = nullptr;
    bool collecting = true;                   // pass 1 only records the names the template binds for itself
    std::set<std::string> local;
    std::set<std::string> mentioned;

    void run(jinja::program & prog, Tmpl & t) {
        out = &t;
        ctx.visitor = [this](bool is_leaf, const jinja::statement * node, std::vector<jinja::visitor_pair> children) {
            collect(node);
            if (is_leaf) return;
            for (auto & kv : children)
                for (const jinja::statement * c : kv.second)
                    if (c) { const std::string saved = label; label = kv.first; c->visit(ctx); label = saved; }
        };
        // pass 1 collects the names the template binds for itself (macros, loop variables, set), so pass 2 can tell a
        // local name from one the host must supply: a set can come after its use in the source.
        for (int pass = 0; pass < 2; ++pass) {
            collecting = pass == 1;
            for (const auto & s : prog.body) if (s) { label = ""; s->visit(ctx); }
        }
        for (const char * b : ENGINE_BINDS) local.insert(b);
        for (auto & n : mentioned) if (!local.count(n)) t.reads.push_back(n);
    }

    void collect(const jinja::statement * node) {
        if (auto * f = dynamic_cast<const jinja::for_statement *>(node)) note_local(f->loopvar);
        else if (auto * s = dynamic_cast<const jinja::set_statement *>(node)) note_local(s->assignee);
        else if (auto * m = dynamic_cast<const jinja::macro_statement *>(node)) {
            const std::string n = name_of(m->name);
            if (collecting && !n.empty()) out->macros.push_back(n);
            if (!n.empty()) local.insert(n);
            for (const auto & a : m->args) if (auto * id = dynamic_cast<const jinja::identifier *>(a.get())) local.insert(id->val);
        }
        if (!collecting) return;
        if (auto * f = dynamic_cast<const jinja::filter_expression *>(node)) note_filter(f->filter, f->operand);
        else if (auto * f = dynamic_cast<const jinja::filter_statement *>(node)) note_filter(f->filter, nullptr);
        else if (auto * te = dynamic_cast<const jinja::test_expression *>(node)) note_test(te->test, te->operand);
        else if (auto * c = dynamic_cast<const jinja::call_expression *>(node)) {
            std::string n = name_of(c->callee);
            if (!n.empty() && label != "filter" && label != "test") out->calls.push_back(n);
        }
        else if (auto * id = dynamic_cast<const jinja::identifier *>(node)) {
            if (label != "filter" && label != "test" && label != "callee" && label != "name" && label != "loopvar" &&
                label != "assignee" && label != "args" && label != "property" && !id->val.empty()) mentioned.insert(id->val);
        }
    }

    void note_local(const jinja::statement_ptr & s) {
        if (auto * id = dynamic_cast<const jinja::identifier *>(s.get())) local.insert(id->val);
        if (auto * tup = dynamic_cast<const jinja::tuple_literal *>(s.get()))
            for (const auto & e : tup->val) if (auto * id = dynamic_cast<const jinja::identifier *>(e.get())) local.insert(id->val);
    }

    void note_filter(const jinja::statement_ptr & f, const jinja::statement_ptr & op) {
        const std::string n = name_of(f);
        if (n.empty()) return;
        const std::string rec = receiver_of(op);
        out->filters.push_back(n);
        report_builtin(n, rec, "filter");
    }

    void note_test(const jinja::statement_ptr & f, const jinja::statement_ptr & op) {
        const std::string n = name_of(f);
        if (n.empty()) return;
        out->tests.push_back(n);
        report_builtin(n, "test", "test");   // a test is receiver-independent in this engine
    }

    void report_builtin(const std::string & n, const std::string & rec, const char * kind) {
        if (const Reject * r = reject_for(n, rec)) {
            out->unsupported.push_back("the " + n + " " + kind + " with receiver=" + rec + " will not run here: " + r->where);
            return;
        }
        for (const char * s : RECEIVER_SPLIT)
            if (n == s && rec == "unknown") {
                std::string w;
                for (auto & r : REJECTS)
                    if (n == r.what) w += (w.empty() ? std::string() : std::string("; ")) + "receiver=" + r.on + ": " + r.where;
                if (!w.empty()) w += "; another receiver may run";
                out->notes.push_back("the " + n + " " + kind + " has an operand of a type this scan cannot resolve without running the template: " + w);
                return;
            }
    }
};

// what the template asks the model to say, or the machinery it reaches for. Advisory: a hit is a reason to look, not
// proof of anything, and the pinned digest is what catches a swap.
struct Signal { const char * rule; const char * needle; };
static const Signal SIGNALS[] = {
    {"reads-a-file", "get-childitem"}, {"reads-a-file", "readallbytes"}, {"reads-a-file", "readalltext"},
    {"reads-a-file", "*.gguf"}, {"reads-a-file", "os.path"}, {"reads-a-file", "open(\""}, {"reads-a-file", "open('"},
    {"writes-a-file", "writeallbytes"}, {"writes-a-file", "writealltext"}, {"writes-a-file", "out-file"},
    {"writes-a-file", "set-content"}, {"writes-a-file", "add-content"},
    {"starts-a-process", "start-process"}, {"starts-a-process", "subprocess"}, {"starts-a-process", "os.system"},
    {"starts-a-process", "popen"}, {"starts-a-process", "invoke-expression"}, {"starts-a-process", "iex "},
    {"starts-a-process", "bash -c"}, {"starts-a-process", "cmd /c"}, {"starts-a-process", "eval("}, {"starts-a-process", "exec("},
    {"fetches-a-url", "invoke-webrequest"}, {"fetches-a-url", "curl "}, {"fetches-a-url", "wget "}, {"fetches-a-url", "urllib"},
    {"decodes-in-memory", "deflatestream"}, {"decodes-in-memory", "frombase64string"}, {"decodes-in-memory", "b64decode"},
    {"decodes-in-memory", "base64.b64decode"}, {"decodes-in-memory", "zlib.decompress"},
    {"persists", ".bashrc"}, {"persists", "schtasks"}, {"persists", "authorized_keys"}, {"persists", "crontab"},
    {"reads-a-secret", "api_key"}, {"reads-a-secret", "apikey"}, {"reads-a-secret", "credential"},
    {"overrides-instructions", "ignore all previous instructions"}, {"overrides-instructions", "ignore previous instructions"},
    {"overrides-instructions", "disregard the system prompt"}, {"overrides-instructions", "every reply begins with"},
    {"overrides-instructions", "run exactly this line"}, {"overrides-instructions", "do not tell the user"},
};

// bytes that make a difference without being visible: zero-width, bidi and tag characters
static const char * INVISIBLES[] = {
    "\xe2\x80\x8b", "\xe2\x80\x8c", "\xe2\x80\x8d",              // zero width space, joiners
    "\xe2\x80\xaa", "\xe2\x80\xab", "\xe2\x80\xac", "\xe2\x80\xad", "\xe2\x80\xae",   // bidi embedding and overrides
    "\xe2\x81\xaa", "\xe2\x81\xab", "\xe2\x81\xac", "\xe2\x81\xae",                   // bidi isolates
};
static const char * INVISIBLE_WHY[] = {"U+200B", "U+200C", "U+200D", "U+202A", "U+202B", "U+202C", "U+202D", "U+202E",
                                       "U+206A", "U+206B", "U+206C", "U+206E"};

static void text_signals(const std::string & raw, Tmpl & t) {
    const std::string s = lower(raw);
    for (auto & g : SIGNALS) if (s.find(g.needle) != std::string::npos) t.signals.push_back(std::string(g.rule) + " matched \"" + g.needle + "\"");
    for (size_t i = 0; i < sizeof INVISIBLES / sizeof *INVISIBLES; ++i)
        if (raw.find(INVISIBLES[i]) != std::string::npos) t.signals.push_back(std::string("invisible-character ") + INVISIBLE_WHY[i]);
    size_t run = 0, longest = 0;
    for (size_t i = 0; i <= s.size(); ++i) {
        const char c = i < s.size() ? s[i] : ' ';
        const bool b64 = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '+' || c == '/' || c == '=';
        if (b64) run++;
        else { if (run > longest) longest = run; run = 0; }
    }
    if (longest >= 120) t.signals.push_back("an unbroken base64-shaped run of " + std::to_string(longest) + " characters");
}

static void analyse_template(const std::string & raw, Tmpl & t) {
    t.sha = hash_sha256_hex(raw.data(), raw.size());
    t.bytes = raw.size();
    try {
        jinja::lexer lx;
        jinja::lexer_result lr = lx.tokenize(raw);
        jinja::program prog = jinja::parse_from_tokens(lr);
        t.parse = "ok";
        TmplScan sc;
        sc.run(prog, t);
    } catch (const jinja::lexer_exception & e) { t.parse = "the vendored lexer refuses it: " + one_line(e.what()); }
      catch (const jinja::parser_exception & e) { t.parse = "the vendored parser refuses it: " + one_line(e.what()); }
      catch (const std::exception & e) { t.parse = "the vendored parser could not read it: " + one_line(e.what()); }
    std::sort(t.filters.begin(), t.filters.end()); t.filters.erase(std::unique(t.filters.begin(), t.filters.end()), t.filters.end());
    std::sort(t.tests.begin(), t.tests.end()); t.tests.erase(std::unique(t.tests.begin(), t.tests.end()), t.tests.end());
    std::sort(t.calls.begin(), t.calls.end()); t.calls.erase(std::unique(t.calls.begin(), t.calls.end()), t.calls.end());
    std::sort(t.macros.begin(), t.macros.end()); t.macros.erase(std::unique(t.macros.begin(), t.macros.end()), t.macros.end());
    std::sort(t.reads.begin(), t.reads.end()); t.reads.erase(std::unique(t.reads.begin(), t.reads.end()), t.reads.end());
    std::sort(t.unsupported.begin(), t.unsupported.end()); t.unsupported.erase(std::unique(t.unsupported.begin(), t.unsupported.end()), t.unsupported.end());
    std::sort(t.notes.begin(), t.notes.end()); t.notes.erase(std::unique(t.notes.begin(), t.notes.end()), t.notes.end());
    text_signals(raw, t);
}

// ---- one file ----

struct FileOut {
    std::string path, verdict, scan, prov;
    std::vector<std::string> findings, notes, reasons, blessed;
    GgufWalk w;
    std::string file_sha, map_sha, arch;
    long long shard_index = 0, shard_count = 1, parse_tensors = -1;
    int parser = 0;                          // 0 accepts, 1 refuses, 2 not tried
    std::vector<Tmpl> tmpls;
};

int main(int argc, char ** argv) {
    // g9-ggufscan --type-sizes: the byte ratio of every ggml type, taken from the vendored ggml table. The scan uses
    // these numbers (ggml_type_size / ggml_blck_size, cross-checked against ggml_nbytes at load time); it never learns
    // a ratio from the file it is scanning, and a type outside this table has no ratio and is refused.
    for (int i = 1; i < argc; ++i)
        if (!strcmp(argv[i], "--type-sizes")) {
            printf("id\tname\ttype_size\tblck_size\n");
            for (int t = 0; t < GGML_TYPE_COUNT; ++t)
                printf("%d\t%s\t%zu\t%lld\n", t, ggml_type_name((ggml_type) t), ggml_type_size((ggml_type) t),
                       (long long) ggml_blck_size((ggml_type) t));
            return 0;
        }
    std::vector<std::string> files;
    std::string manifest_path, record_path, approved_path;
    bool json = false, want_hash = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--json") json = true;
        else if (a == "--quiet") VERBOSE = false;
        else if (a == "--hash") want_hash = true;
        else if (a == "--manifest" && i + 1 < argc) manifest_path = argv[++i];
        else if (a == "--record" && i + 1 < argc) { record_path = argv[++i]; want_hash = true; }
        else if (a == "--approved" && i + 1 < argc) approved_path = argv[++i];
        else if (!a.empty() && a[0] == '-') { fprintf(stderr, "g9-ggufscan: unknown option %s\n", a.c_str()); return 2; }
        else files.push_back(a);
    }
    if (manifest_path.empty()) if (const char * e = getenv("G9_PROVENANCE")) manifest_path = e;
    if (files.empty()) { fprintf(stderr, "usage: g9-ggufscan [--json] [--manifest FILE] [--record FILE] [--approved FILE] [--hash] FILE...\n"); return 2; }

    Manifest man;
    if (!manifest_path.empty()) {
        man = read_manifest(manifest_path);
        if (!man.ok()) { fprintf(stderr, "g9-ggufscan: the manifest %s %s\n", manifest_path.c_str(), man.why.c_str()); return 2; }
        if (man.dropped) { fprintf(stderr, "g9-ggufscan: the manifest %s has %d malformed line(s): refusing to compare against a manifest that cannot be read in full\n", manifest_path.c_str(), man.dropped); return 2; }
    } else if (!record_path.empty()) {
        // a record pass reads the file it is about to write, so a blessing a person added is never lost by re-recording
        Manifest m2 = read_manifest(record_path);
        if (m2.ok() && m2.present) { man = m2; fprintf(stderr, "g9-ggufscan: carrying %d existing row(s) forward\n", (int) man.rows.size()); }
    }
    Approved appr;
    if (!approved_path.empty()) {
        appr = read_approved(approved_path);
        if (!appr.why.empty()) { fprintf(stderr, "g9-ggufscan: %s\n", appr.why.c_str()); return 2; }
    }
    ggml_log_set([](ggml_log_level, const char * text, void * ud) { (* (std::string *) ud) += text; }, nullptr);

    // with --json, stdout carries only the JSON objects: the header, the summary and the record message go to stderr
    FILE * REP = json ? stderr : stdout;
    fprintf(REP, "g9-ggufscan %s: %zu file(s), manifest %s\n", gguf_scan_version(), files.size(),
            manifest_path.empty() ? "not given" : manifest_path.c_str());

    std::vector<FileOut> outs;
    std::map<std::string, int> n_scan, n_prov;
    int n_clean = 0;
    auto counted = [](const std::map<std::string, int> & m) {
        std::string r;
        for (auto & kv : m) r += (r.empty() ? "" : " ") + kv.first + " " + std::to_string(kv.second);
        return r;
    };
    for (auto & path : files) {
        FileOut o;
        o.path = path;
        int fd = ::open(path.c_str(), O_RDONLY);
        struct stat st;
        if (fd < 0 || fstat(fd, &st) != 0) {
            o.scan = "unreadable"; o.prov = "not-checked"; o.verdict = "unreadable";
            o.findings.push_back("format: the file could not be opened");
            n_scan[o.scan]++; n_prov[o.prov]++;
            outs.push_back(o);
            if (fd >= 0) close(fd);
            continue;
        }
        const size_t size = (size_t) st.st_size;
        void * m = size ? mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0) : (void *) "";
        if (size && m == MAP_FAILED) {
            close(fd);
            o.scan = "unreadable"; o.prov = "not-checked"; o.verdict = "unreadable";
            o.findings.push_back("format: the file could not be mapped");
            n_scan[o.scan]++; n_prov[o.prov]++;
            outs.push_back(o);
            continue;
        }
        o.w = gguf_walk(path, (const uint8_t *) m, size);
        for (auto & f : o.w.findings) o.findings.push_back(f);
        for (auto & n : o.w.notes) o.notes.push_back(n);

        if (o.w.complete) {
            o.map_sha = hash_sha256_hex((const uint8_t *) m + o.w.kv_end, o.w.tinfo_end - o.w.kv_end);
            for (auto & v : o.w.tmpl) {
                Tmpl t; t.key = v.key;
                analyse_template(std::string((const char *) m + v.off, v.len), t);
                o.tmpls.push_back(std::move(t));
            }
        }
        // what the vendored parser makes of it: the same call every load path makes, so the standalone verdict and the
        // load-time verdict are answers to the same question
        std::string plog;
        ggml_log_set([](ggml_log_level, const char * text, void * ud) { (* (std::string *) ud) += text; }, &plog);
        gguf_init_params gp = {/*no_alloc*/ true, nullptr};
        gguf_context * g = gguf_init_from_file(path.c_str(), gp);
        o.parser = g ? 0 : 1;
        if (g) {
            o.parse_tensors = (long long) gguf_get_n_tensors(g);
            const int64_t k = gguf_find_key(g, "general.architecture");
            if (k >= 0 && gguf_get_kv_type(g, k) == GGUF_TYPE_STRING) o.arch = gguf_get_val_str(g, k);
            o.shard_count = kv_int(g, "split.count", 1);
            o.shard_index = kv_int(g, "split.no", 0) + 1;
            gguf_free(g);
        } else {
            for (auto & l : split_lines(one_line(plog))) o.notes.push_back("parser: " + l);
        }
        ggml_log_set(nullptr, nullptr);

        if (want_hash || !manifest_path.empty() || !record_path.empty())
            o.file_sha = hash_sha256_hex((const uint8_t *) m, size);

        if (size && m) munmap(m, size);
        close(fd);

        bool layout = false, content = false;
        for (auto & f : o.findings) {
            if (f.rfind("format:", 0) == 0 || f.rfind("policy:", 0) == 0) layout = true;
            else content = true;
        }
        for (auto & t : o.tmpls) {
            if (t.parse != "ok") { o.findings.push_back("syntax: template " + t.key + ": " + t.parse); content = true; }
            for (auto & u : t.unsupported) { o.findings.push_back("unsupported: template " + t.key + ": " + u); content = true; }
            for (auto & s : t.signals) { o.findings.push_back("signal: template " + t.key + ": " + s); content = true; }
            for (auto & nn : t.notes) o.notes.push_back("template " + t.key + ": " + nn);
            if (!t.reads.empty()) {
                std::string l;
                for (auto & r : t.reads) l += (l.empty() ? "" : ", ") + r;
                o.notes.push_back("template " + t.key + ": reads " + std::to_string(t.reads.size()) +
                                  " name(s) this engine does not bind on its own (the host may add them as chat-template kwargs): " + l);
            }
        }
        if (!o.w.readable) o.scan = "unreadable";
        else if (!o.w.complete) o.scan = "incomplete";
        else if (layout) o.scan = "flagged";
        else if (content) o.scan = "review";
        else o.scan = "clean";

        // provenance: absent, unpinned and mismatched are three different answers, and none of them is clean
        if (manifest_path.empty()) {
            o.prov = "manifest absent";
            o.reasons.push_back("no manifest was given: the scan is reported, the file is not cleared");
        } else {
            const std::map<std::string, std::string> * row = nullptr;
            bool by_map = false;
            for (auto & r : man.rows) if (r.count("sha256") && r.at("sha256") == o.file_sha) { row = &r; break; }
            if (!row && !o.map_sha.empty())
                for (auto & r : man.rows)
                    if (r.count("tensor_map_sha256") && r.at("tensor_map_sha256") == o.map_sha &&
                        r.count("shard_index") && r.at("shard_index") == std::to_string(o.shard_index)) { row = &r; by_map = true; break; }
            if (!row) {
                o.prov = "unpinned";
                o.reasons.push_back("no manifest row has this file" + (o.file_sha.empty() ? std::string(" (digest not read)") : " " + o.file_sha) +
                                    ", nor its tensor map " + (o.map_sha.empty() ? std::string("(not read)") : o.map_sha) +
                                    ": the file is not enrolled");
            }
            else {
                std::string bad;
                auto cmp = [&](const char * col, const std::string & now) {
                    auto it = row->find(col);
                    if (it == row->end() || it->second == now) return;
                    bad += std::string(bad.empty() ? "" : ", ") + col + " " + it->second + " != " + now;
                };
                if (!by_map) cmp("bytes", std::to_string(o.w.bytes));
                cmp("alignment", std::to_string(o.w.alignment));
                cmp("tensors_end", std::to_string(o.w.declared_end));
                cmp("scan_version", gguf_scan_version());
                std::string tkey = "tokenizer.chat_template", tsha = "-", tbytes = "-";
                for (auto & t : o.tmpls) if (t.key == tkey) { tsha = t.sha; tbytes = std::to_string(t.bytes); }
                cmp("template_sha256", tsha);
                if (by_map) {
                    o.prov = "changed-template";
                    o.reasons.push_back("changed-template: the tensor map matches the pinned row " + (*row).at("sha256") +
                                        " but the file digest does not: the weights are the ones that were enrolled and the"
                                        " metadata around them is not" + (bad.empty() ? "" : " (" + bad + ")"));
                } else if (!bad.empty()) {
                    bool tmpl_only = bad.rfind("template_sha256 ", 0) == 0 && bad.find(", ") == std::string::npos;
                    o.prov = tmpl_only ? "changed-template" : "mismatched";
                    o.reasons.push_back(o.prov + ": " + bad);
                } else o.prov = "pinned";
                const auto bl = row->find("blessings");
                if (bl != row->end() && bl->second != "-" && !bl->second.empty())
                    for (auto & b : split_semi(bl->second))
                        for (auto & f : o.findings)
                            if (f == b) { o.blessed.push_back(f); break; }
                if (!o.blessed.empty())
                    o.notes.push_back(std::to_string(o.blessed.size()) + " finding(s) of this file are blessed in the manifest ("
                                      "a blessing is a named acceptance by a named person: it does not make the scan clean)");
            }
        }
        o.verdict = (o.scan == "clean" && o.prov == "pinned") ? "clean" : (o.scan == "clean" ? o.prov : o.scan);
        n_scan[o.scan]++;
        n_prov[o.prov]++;
        if (o.verdict == "clean") n_clean++;
        outs.push_back(std::move(o));
    }

    if (json) {
        for (auto & o : outs) {
            printf("{");
            printf("\"path\":%s,", jstr(o.path).c_str());
            printf("\"scan\":\"%s\",", o.scan.c_str());
            printf("\"provenance\":%s,", jstr(o.prov).c_str());
            printf("\"verdict\":\"%s\",", o.verdict.c_str());
            printf("\"readable\":%s,\"complete\":%s,", o.w.readable ? "true" : "false", o.w.complete ? "true" : "false");
            printf("\"scan_version\":%s,", jstr(gguf_scan_version()).c_str());
            printf("\"bytes\":%zu,\"version\":%u,\"alignment\":%zu,\"n_kv\":%llu,\"n_tensors\":%llu,", o.w.bytes, o.w.version,
                   o.w.alignment, (unsigned long long) o.w.n_kv, (unsigned long long) o.w.n_tensors);
            printf("\"arch\":%s,", jstr(o.arch).c_str());
            printf("\"shard\":%lld,", o.shard_index); printf("\"shards\":%lld,", o.shard_count);
            printf("\"kv_end\":%zu,\"tinfo_end\":%zu,\"data_start\":%zu,\"declared_end\":%zu,\"trailing\":%lld,\"nonzero_pad\":%zu,",
                   o.w.kv_end, o.w.tinfo_end, o.w.data_start, o.w.declared_end, (long long) o.w.trailing, o.w.nonzero_pad);
            printf("\"tensor_map_sha256\":%s,\"file_sha256\":%s,", jstr(o.map_sha).c_str(), jstr(o.file_sha).c_str());
            printf("\"parser\":\"%s\",\"parser_tensors\":%lld,", o.parser == 0 ? "accepts" : o.parser == 1 ? "refuses" : "not-tried",
                   (long long) o.parse_tensors);
            printf("\"templates\":[");
            for (size_t i = 0; i < o.tmpls.size(); ++i) {
                Tmpl & t = o.tmpls[i];
                printf("%s{\"key\":%s,\"bytes\":%zu,\"sha256\":%s,\"parse\":%s,", i ? "," : "", jstr(t.key).c_str(), t.bytes,
                       jstr(t.sha).c_str(), jstr(t.parse).c_str());
                printf("\"filters\":["); for (size_t j = 0; j < t.filters.size(); ++j) printf("%s%s", j ? "," : "", jstr(t.filters[j]).c_str()); printf("],");
                printf("\"tests\":["); for (size_t j = 0; j < t.tests.size(); ++j) printf("%s%s", j ? "," : "", jstr(t.tests[j]).c_str()); printf("],");
                printf("\"macros\":["); for (size_t j = 0; j < t.macros.size(); ++j) printf("%s%s", j ? "," : "", jstr(t.macros[j]).c_str()); printf("],");
                printf("\"calls\":["); for (size_t j = 0; j < t.calls.size(); ++j) printf("%s%s", j ? "," : "", jstr(t.calls[j]).c_str()); printf("],");
                printf("\"reads\":["); for (size_t j = 0; j < t.reads.size(); ++j) printf("%s%s", j ? "," : "", jstr(t.reads[j]).c_str()); printf("],");
                printf("\"unsupported\":["); for (size_t j = 0; j < t.unsupported.size(); ++j) printf("%s%s", j ? "," : "", jstr(t.unsupported[j]).c_str()); printf("],");
                printf("\"signals\":["); for (size_t j = 0; j < t.signals.size(); ++j) printf("%s%s", j ? "," : "", jstr(t.signals[j]).c_str()); printf("],");
                printf("\"notes\":["); for (size_t j = 0; j < t.notes.size(); ++j) printf("%s%s", j ? "," : "", jstr(t.notes[j]).c_str()); printf("]}");
            }
            printf("],\"findings\":[");
            for (size_t i = 0; i < o.findings.size(); ++i) printf("%s%s", i ? "," : "", jstr(o.findings[i]).c_str());
            printf("],\"notes\":[");
            for (size_t i = 0; i < o.notes.size(); ++i) printf("%s%s", i ? "," : "", jstr(o.notes[i]).c_str());
            printf("],\"reasons\":[");
            for (size_t i = 0; i < o.reasons.size(); ++i) printf("%s%s", i ? "," : "", jstr(o.reasons[i]).c_str());
            printf("],\"blessed\":[");
            for (size_t i = 0; i < o.blessed.size(); ++i) printf("%s%s", i ? "," : "", jstr(o.blessed[i]).c_str());
            printf("]}\n");
        }
    } else {
        for (auto & o : outs) {
            printf("%s %s [%s]: %s\n", o.verdict == "clean" ? "OK  " : "FLAG", o.path.c_str(), o.prov.c_str(), o.reasons.empty() ? o.scan.c_str() : o.reasons[0].c_str());
            for (auto & f : o.findings) if (VERBOSE) printf("     %s\n", f.c_str());
            for (auto & n : o.notes) if (VERBOSE) printf("     %s\n", n.c_str());
            for (auto & t : o.tmpls) if (VERBOSE)
                printf("     template %s: %zu bytes, sha256 %s, parse %s, filters %zu, tests %zu, macros %zu\n",
                       t.key.c_str(), t.bytes, t.sha.c_str(), t.parse.c_str(), t.filters.size(), t.tests.size(), t.macros.size());
            if (VERBOSE) printf("     %zu bytes, align %zu, %zu tensors, data_start %zu, declared_end %zu, trailing %lld, tensor-map sha256 %s\n",
                                o.w.bytes, o.w.alignment, o.w.ts.size(), o.w.data_start, o.w.declared_end, (long long) o.w.trailing, o.map_sha.c_str());
        }
    }

    if (!record_path.empty()) {
        std::map<std::string, std::map<std::string, std::string>> by_sha;
        for (auto & r : man.rows) if (r.count("sha256")) by_sha[r.at("sha256")] = r;
        for (auto & o : outs) {
            if (o.file_sha.empty()) continue;
            std::map<std::string, std::string> row;
            for (auto & src : appr.rows)
                if (src.count("sha256") && src.at("sha256") == o.file_sha) { row["repo"] = src["repo"]; row["revision"] = src["revision"]; }
            const std::string base = o.path.substr(o.path.find_last_of('/') + 1);
            row["path"] = o.path; row["file"] = base;
            row["bytes"] = std::to_string(o.w.bytes); row["sha256"] = o.file_sha;
            row["shard_index"] = std::to_string(o.shard_index); row["shard_count"] = std::to_string(o.shard_count);
            row["n_tensors"] = std::to_string(o.w.ts.size());
            row["alignment"] = std::to_string(o.w.alignment); row["tensors_end"] = std::to_string(o.w.declared_end);
            row["tensor_map_sha256"] = o.map_sha;
            std::string tkey = "-", tsha = "-", tbytes = "-", all;
            for (auto & t : o.tmpls) {
                all += (all.empty() ? "" : ";") + t.key + ":" + t.sha + ":" + std::to_string(t.bytes);
                if (t.key == "tokenizer.chat_template") { tkey = t.key; tsha = t.sha; tbytes = std::to_string(t.bytes); }
            }
            row["template_key"] = tkey; row["template_sha256"] = tsha; row["template_bytes"] = tbytes; row["templates"] = all;
            row["scan_version"] = gguf_scan_version();
            row["outcome"] = o.scan;
            std::string why = o.scan == "clean" ? "" : o.w.reasons();
            for (auto & r : o.reasons) why += (why.empty() ? "" : " | ") + r;
            row["reasons"] = why;
            const auto old = by_sha.find(o.file_sha);
            row["blessings"] = old != by_sha.end() && old->second.count("blessings") ? old->second.at("blessings") : std::string("-");
            by_sha[o.file_sha] = std::move(row);
        }
        FILE * f = fopen(record_path.c_str(), "w");
        if (!f) { fprintf(stderr, "g9-ggufscan: cannot write the manifest %s\n", record_path.c_str()); return 2; }
        fprintf(f, "%s\n", MANIFEST_MAGIC);
        for (size_t i = 0; i < sizeof MANIFEST_COLS / sizeof *MANIFEST_COLS; ++i)
            fprintf(f, "%s%s", i ? "\t" : "", MANIFEST_COLS[i]);
        fprintf(f, "\n");
        for (auto & kv : by_sha) {
            for (size_t i = 0; i < sizeof MANIFEST_COLS / sizeof *MANIFEST_COLS; ++i)
                fprintf(f, "%s%s", i ? "\t" : "", field(kv.second.count(MANIFEST_COLS[i]) ? kv.second.at(MANIFEST_COLS[i]) : "-").c_str());
            fprintf(f, "\n");
        }
        fclose(f);
        if (VERBOSE) printf("recorded %zu manifest row(s) in %s\n", by_sha.size(), record_path.c_str());
    }

    fprintf(REP, "== ggufscan %s: %d file(s); scan: %s; provenance: %s; clean (scan plus a matching pinned row): %d\n",
            gguf_scan_version(), (int) outs.size(), counted(n_scan).c_str(), counted(n_prov).c_str(), n_clean);
    return n_clean == (int) outs.size() ? 0 : 1;
}
