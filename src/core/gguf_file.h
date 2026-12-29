// GGUF file: metadata + tensor table (via vendored gguf.cpp) and a read-only mmap of the data.
#pragma once
#include <cstdint>
#include <cstddef>
#include <map>
#include <string>
#include <vector>
#include <unordered_map>
#include "ggml.h"

struct gguf_context;

namespace g9 {

struct TensorInfo {
    std::string name;
    ggml_type   type;
    int         n_dims = 0;
    int64_t     ne[4] = {1, 1, 1, 1};
    size_t      offset = 0;   // from the start of its file
    int         file = 0;     // split GGUFs: 0 the first file, k the k-th of the others that were found
    size_t      nbytes = 0;
    const uint8_t * own = nullptr;   // bytes that replace the file's (GGUFFile::replace)
    bool        f32 = false;  // loaded as fp32 rows: a GDN alpha / beta whose partner has another type (GGUFFile::pair_types)
    int64_t     nrows() const { return ne[1] * ne[2] * ne[3]; }
    size_t      row_bytes() const { return ggml_row_size(type, ne[0]); }
};

// a LoRA pair the model multiplies beside a matrix W[N][K]: y += s * B (A x) (adapter.h). fp16
struct LowRank {
    int64_t K = 0, N = 0, r = 0;
    float s = 1;
    std::vector<uint16_t> A, B;      // [r][K], [r][N] (B transposed)
    size_t bytes() const { return (A.size() + B.size()) * 2; }
};

// The common validation walk: one pass over the magic, the header counts, the key-value section and the tensor-info
// section of one GGUF file, over its raw bytes. It runs before any value is converted (BL-21 raw integer type tags),
// validates names and keys while their original lengths are still known (BL-18 embedded NULs, duplicates), and computes
// the byte ranges the tensor table describes (BL-15: block geometry, alignment, gaps, padding, trailing bytes).
// Findings are tagged: "format:" is a byte that contradicts the format, "policy:" is a byte the format allows that this
// engine refuses. Notes are diagnostic only (payload classification, template inventory) and never make a file clean.
// An unreadable file, a walk that stopped early, or an unknown type id is never clean.
struct GgufWalk {
    std::string path;
    bool     readable = false;        // the file was opened and its bytes were available
    bool     complete = false;        // the walk read the whole key-value and tensor-info sections
    uint32_t version  = 0;            // the GGUF version the file states
    size_t   bytes    = 0;            // the file's size
    size_t   alignment = 0;           // general.alignment, or GGUF_DEFAULT_ALIGNMENT
    uint64_t n_kv = 0, n_tensors = 0; // the counts the header states
    size_t   kv_end = 0;              // first byte after the key-value section
    size_t   tinfo_end = 0;           // first byte after the tensor-info section
    size_t   data_start = 0;          // tinfo_end aligned up: where tensor offsets are measured from
    size_t   declared_end = 0;        // data_start + the largest (offset + nbytes) the table states
    int64_t  trailing = 0;            // bytes - declared_end, once the walk is complete
    size_t   nonzero_pad = 0;         // non-zero bytes found where the format says padding
    struct Tensor {
        std::string name;
        int64_t   type = -1;          // the ggml type id exactly as the file states it
        int       n_dims = 0;
        int64_t   ne[4] = {1, 1, 1, 1};
        uint64_t  off = 0;            // from data_start
        uint64_t  nbytes = 0;         // from ggml's own type table (ggml_type_size / ggml_blck_size)
    };
    struct Value {                    // a string value kept as raw bytes: nothing is converted, digested or executed here
        std::string key;
        size_t off = 0, len = 0;
    };
    std::vector<Tensor> ts;
    std::vector<Value>  tmpl;         // tokenizer.chat_template and tokenizer.chat_template.* string values
    std::vector<std::string> findings, notes;
    bool clean() const { return readable && complete && findings.empty(); }
    std::string reasons() const;      // the findings, joined for one line of output
};

// the walk over bytes that are already mapped; it reads no tensor data, only the padding between tensors
GgufWalk gguf_walk(const std::string & path, const uint8_t * p, size_t n);
// the walk over a file: open, map, walk, unmap
GgufWalk gguf_walk(const std::string & path);
// the walk plus the refusal every consumer applies before it accepts a file: throws std::runtime_error with each reason
void gguf_validate(const std::string & path);
// what a region of bytes that no header describes looks like: a known file signature, its entropy, its non-zero count.
// Diagnostic only: no signature is not evidence that the bytes are harmless.
std::string gguf_classify(const uint8_t * p, size_t n);

// the rules this walk implements, named; a provenance record is only comparable to a scan of the same version
const char * gguf_scan_version();

class GGUFFile {
public:
    GGUFFile() = default;
    ~GGUFFile();
    GGUFFile(const GGUFFile &) = delete;
    GGUFFile & operator=(const GGUFFile &) = delete;

    // throws std::runtime_error. A split model (<stem>-00001-of-0000N.gguf, split.count N): the first file; the other
    // N - 1 are opened next to it and their tensors join the table (metadata comes from the first file).
    // A Qwen4 file 1 whose n-gram table (its only tensor in the other files) is not next to it opens without it
    // (G9_GGUF_PARTS, default 1; 0: an error, as 2.1.2): n_missing() is then 1 and the model looks for the table itself
    // (G9_PLE). Any other missing file is an error.
    void open(const std::string & path) { open(path, false); }
    // one file of a split model on its own, whatever its number: a Qwen4 n-gram table that was moved (G9_PLE)
    void open_part(const std::string & path) { open(path, true); }

    const std::string & path() const { return path_; }
    const std::string & arch() const { return arch_; }
    // Whole-file identity checks must never treat disjoint shard mappings as contiguous.
    const uint8_t * single_file_data() const { return extra_.empty() && !n_missing_ ? map_ : nullptr; }
    size_t file_size() const { return size_ + extra_size_; }   // all files of a split model
    int n_files() const { return 1 + (int) extra_.size(); }
    int64_t n_missing() const { return n_missing_; }                    // tensors of split files not found (see open)
    const std::vector<std::string> & missing_files() const { return missing_; }

    // metadata; keys starting with '.' get the arch prefix ("." + "block_count" -> "qwen35.block_count")
    bool        has(const std::string & key) const;
    int64_t     get_int(const std::string & key) const;                 // any integer or bool type; throws if missing
    int64_t     get_int(const std::string & key, int64_t def) const;
    double      get_f(const std::string & key) const;                   // any numeric type
    double      get_f(const std::string & key, double def) const;
    std::string get_str(const std::string & key, const std::string & def = "") const;
    // scalar or array of numbers/bools; a scalar is broadcast to n (when n > 0)
    std::vector<int64_t> get_int_arr(const std::string & key, size_t n = 0) const;
    std::vector<double>  get_f_arr(const std::string & key, size_t n = 0) const;
    bool        is_array(const std::string & key) const;                // a one-element array is still an array
    int64_t     arr_len(const std::string & key) const;                 // entries of a string array; -1 when absent or not an array
    std::vector<std::string> keys() const;
    std::string describe(const std::string & key) const;                // printable value

    const std::vector<TensorInfo> & tensors() const { return tensors_; }
    const TensorInfo * find(const std::string & name) const;
    const TensorInfo & at(const std::string & name) const;              // throws if missing
    const uint8_t * data(const TensorInfo & t) const { return t.own ? t.own : (t.file ? extra_[t.file - 1].map : map_) + t.offset; }
    // Release only full file-backed pages. A later split rank can still need the same tensor.
    void discard_pages(const TensorInfo & t) const;
    // other bytes, in another type if given, for one matrix or array of the same shape (LoRA adapters: adapter.h)
    void replace(const std::string & name, ggml_type type, std::vector<uint8_t> && bytes);
    bool replaced() const { return !own_.empty(); }
    std::map<std::string, std::vector<LowRank>> low_rank;   // per matrix, in adapter order
    // what an adapter that is applied later will need, for the fit check (adapter.h adapter_plan): a matrix's stored type, and the
    // bytes beside it
    std::map<std::string, ggml_type> planned_type;
    std::map<std::string, size_t> planned_beside;
    bool stacked_adapters = false;   // runtime loaded through --lora/G9_LORA
    const std::string & file_path(const TensorInfo & t) const { return t.file ? extra_[t.file - 1].path : path_; }

private:
    void open(const std::string & path, bool alone);
    void pair_types();
    std::string key_(const std::string & k) const;
    int64_t     id_(const std::string & k) const;

    std::string path_, arch_;
    gguf_context * g_ = nullptr;
    ggml_context * meta_ = nullptr;
    const uint8_t * map_ = nullptr;
    size_t size_ = 0;
    int fd_ = -1;
    std::vector<TensorInfo> tensors_;
    struct Extra {   // a further file of a split model
        std::string path;
        gguf_context * g = nullptr;
        ggml_context * meta = nullptr;
        const uint8_t * map = nullptr;
        size_t size = 0;
        int fd = -1;
        GgufWalk walk;               // its own validation walk: every shard is checked on its own bytes
    };
    std::vector<Extra> extra_;
    size_t extra_size_ = 0;
    void add_tensors(gguf_context * g, ggml_context * meta, size_t size, int file, const std::string & path, const GgufWalk & w);
    // the common validation walk over a file that is already mapped: throws with the named reason of every finding
    static GgufWalk scan_check(const std::string & path, const uint8_t * p, size_t n);
    std::unordered_map<std::string, size_t> idx_;
    std::unordered_map<std::string, std::vector<uint8_t>> own_;
    std::vector<std::string> missing_;
    int64_t n_missing_ = 0;
};

const char * type_name(ggml_type t);

// G9_LOAD_CHECK (default 1): the load-time checks of crafted or mismatched files added in 2.1.3 (n-gram table rows,
// PLE head count, zero head counts, matrix types without a prefill kernel, MTP head shapes). 0: off, as 2.1.2.
bool load_checks();

// "blk.<i>.<...>" -> i; -1 for any other name (no digits, a sign, or no '.' after the number)
int blk_index(const std::string & name);

} // namespace g9
