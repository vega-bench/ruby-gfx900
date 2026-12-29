// v4 weight layout: lossless repack of any ggml type for "one lane per row" matvecs.
//
// A row is cut into superblocks of g ggml blocks, g the smallest of {1, 2, 4, ...} for which a superblock is whole
// dwords (W words); bytes keep their GGUF order inside a superblock, so per-type decode code reads it as the block.
// When a row is not whole superblocks (Inkling: K = 2304 = 9 blocks), the last superblock holds the rem = nb % g
// remaining blocks in W_tail = ceil(rem * bs / 4) words (at most 3 bytes of padding per row).
// Rows are grouped by 64 (one wave, lane = row; the last group is zero-padded). For row group rg and superblock j the
// 64 lanes' words are stored together: full superblocks as W/4 quads (lane-major, 16 B per lane -> one 1 KiB
// dwordx4 load per wave) then the W%4 tail words (lane-major, 4 B per lane); the partial superblock as W_tail
// lane-major dwords. Expert tensors (ne[2] > 1) are stored one matrix after the other.
#pragma once
#include <vector>
#include <cstdint>
#include <cstddef>
#include <string>
#include "ggml.h"

namespace g9 {

struct V4Layout {
    ggml_type type = GGML_TYPE_COUNT;
    int64_t K = 0;          // row length (elements)
    int64_t N = 0;          // rows per matrix
    int64_t n_mat = 1;      // matrices (experts)
    int     blck = 0;       // elements per ggml block
    int     bs = 0;         // bytes per ggml block
    int     g = 0;          // ggml blocks per superblock
    int     W = 0;          // dwords per full superblock
    int64_t nsb_full = 0;   // full superblocks per row
    int     rem = 0;        // ggml blocks in the partial superblock (0: none)
    int     W_tail = 0;     // dwords of the partial superblock
    int64_t n_rg = 0;       // 64-row groups per matrix
    size_t  rg_bytes = 0;   // one row group
    size_t  mat_bytes = 0;  // one matrix (padded rows included)
    size_t  bytes = 0;      // all matrices
    bool    row = false;    // ROW layout: ggml's own row-major bytes (the fork kernels' layout, mv_row.inc)
    bool    r11 = false;    // routed K-quants: same v4 offsets and sizes, R11 word contents
    size_t  row_bytes = 0;  // ROW: bytes per row
    int     r4 = 0;         // ROW + R4 repack (ruby): from 1 IQ3_XXS, 2 IQ3_S, 3 IQ2_XXS, 4 IQ2_XS, 5 IQ2_S (row4_layout)
    int     cut = 1;        // row split: N is 1 / cut of the file's rows. Choices that set the order of a sum go by the whole matrix:
    int64_t Nf() const { return N * cut; }
    int64_t rgf() const { return n_rg * cut; }
    int64_t nsb() const { return nsb_full + (rem ? 1 : 0); }
    int     words(int64_t sb) const { return sb < nsb_full ? W : W_tail; }
};

bool v4_supported(ggml_type t);
V4Layout v4_layout(ggml_type t, int64_t K, int64_t N, int64_t n_mat = 1);   // throws if unsupported
V4Layout row_layout(ggml_type t, int64_t K, int64_t N, int64_t n_mat = 1);  // ROW: the GGUF bytes as they are
// GDN alpha / beta (qwen35, N <= 64): the fused k_gdn_head reads q8_0 rows (pick_layout), bf16 rows as they are (the
// GSQ files) or fp32 rows. Any other type (fine-tunes ship Q4_K, F32, ...) is uploaded as fp32 rows, dequantised by
// ggml at load. Returns the raw row type, or GGML_TYPE_COUNT for pick_layout (other tensors, q8_0, G9_NO_FUSE).
// f32: its partner has another type (TensorInfo::f32), so fp32 rows whatever t is.
ggml_type gdn_ab_raw(ggml_type t, const std::string & name, int64_t N, int64_t n_mat, bool f32 = false);
// ROW + R4 (ruby): a lossless repack of IQ3_XXS / IQ3_S rows into 4-bit codes. Both grids use 8 magnitudes, so a
// weight is sign << 3 | magnitude index. A 256-weight super-block becomes 136 bytes laid out as IQ4_XS: d (fp16, as
// in the GGUF), 2 zero bytes, 8 x 4-bit sub-block scales (sub-block c at bits 4c), then for sub-block c 16 bytes at
// 8 + 16c, byte j: low nibble = weight 32c + j, high nibble = weight 32c + 16 + j. Value = d (1 + 2 s) m (x 1/4 for
// IQ3_XXS): ggml's own dequant, exactly. 4.25 bits a weight (IQ3_XXS 3.06, IQ3_S 3.44).
// The IQ2 types (magnitudes {8, 25, 43}, value d (1 + 2 s) m / 8): IQ2_XXS as above (a scale a 32 weights); IQ2_XS /
// IQ2_S have a scale a 16 weights: 144-byte blocks, 16 nibbles at bytes 4..11 (nibble 2c: weights 32c..32c+15, 2c+1:
// the next 16), codes at 16 + 16c. 4.25 / 4.5 bits a weight (IQ2_XXS 2.06, IQ2_XS 2.31, IQ2_S 2.56).
bool     r4_type(ggml_type t);
V4Layout row4_layout(ggml_type t, int64_t K, int64_t N, int64_t n_mat = 1);
// src: GGUF data (n_mat * N rows of ggml_row_size(t, K) bytes); dst: L.bytes (ROW: a copy)
void v4_pack(const V4Layout & L, const uint8_t * src, uint8_t * dst);
// The same bytes in pieces of about `limit` at most, for a staging buffer smaller than the matrix: whole matrices of a stack,
// or groups of rows of one. A piece's src / dst: where its bytes start in the whole.
struct PackPiece { V4Layout L; size_t src = 0, dst = 0; };
std::vector<PackPiece> v4_pieces(const V4Layout & L, size_t limit);
void v4_unpack(const V4Layout & L, const uint8_t * src, uint8_t * dst);

// byte offset of (row, superblock, word) inside one matrix
inline size_t v4_word_offset(const V4Layout & L, int64_t row, int64_t sb, int w) {
    const int64_t rg = row / 64, lane = row % 64;
    const size_t base = (size_t) rg * L.rg_bytes + (size_t) sb * L.W * 256;
    if (sb >= L.nsb_full) return base + (size_t) w * 256 + lane * 4;
    const int Q = L.W / 4;
    if (w < 4 * Q) return base + (size_t) (w / 4) * 1024 + lane * 16 + (w % 4) * 4;
    return base + (size_t) Q * 1024 + (size_t) (w - 4 * Q) * 256 + lane * 4;
}

} // namespace g9
