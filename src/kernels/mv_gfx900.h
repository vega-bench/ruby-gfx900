// Matvecs for gfx900 (Vega 10 / MI25: no v_dot4, no v_dot2): mv_gfx900.hip, built for that target only (G9_GFX900).
// Every result is bit-identical to mv.hip's kernel for the same matrix (mv9_ok_*, lm9_ok), for every number of columns.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#ifndef G9_MV9_HOST_ONLY
#include "mv.h"
#include "device.h"
#include "dgraph.h"
#endif

namespace g9 {

constexpr int MV9_COLS = 24;       // columns a launch: the weights are read once for all of them
constexpr int MV9_JOBS = 5;
constexpr int MV9_K = 17408;       // covers Qwen3.8-27B ffn_down (8704 on 2-card, 17408 on 1-card) and eh_proj (10240)

// yf: lines of 16 floats. For each block of 32 activations a line of the columns' scales (two past 16 columns), then two lines a column
// of their values, the first at float mv9_v0(lpb)
constexpr int mv9_lpb(int nt) { return (nt > 16 ? 2 : 1) + 2 * nt; }
constexpr int mv9_v0(int lpb) { return lpb & 1 ? 16 : 32; }

constexpr size_t PK16_RELAYOUT_MAX_BYTES = (size_t) 16 << 20;   // <= 16 MiB fixed staging cap for streaming pk16_relayout
inline int64_t pk16_relayout_chunk_rgs(size_t rg_bytes, int64_t n_rg, size_t cap = PK16_RELAYOUT_MAX_BYTES) {
    if (rg_bytes == 0 || n_rg <= 0) return 0;
    const int64_t by_cap = std::max<int64_t>(1, (int64_t) (cap / rg_bytes));
    return std::min(n_rg, by_cap);
}

#ifndef G9_MV9_HOST_ONLY
// scratch of one model instance (one stream): the activations unpacked for scalar loads, the split blocks' flags
struct Mv9Buf {
    DevBuf yf, fl, yl;
    uint32_t seq = 0;
    bool rel = false;   // a decode graph's pass: the launches count from seq0, its value at the pass's start, which is at mv9_step() too
    uint32_t seq0 = 0;
    bool pk16_auto = false;   // dense Q8_0 MTP verify: auto-enable k_mv9_pk16 for nt >= 6 when G9_MV9_PK16 is unset
    DInt next() { ++seq; return rel ? DInt::rel((int) (seq - seq0)) : DInt((int) seq); }
    uint32_t pre = 0;   // tag of the q8_1 rows whose values are in yf already, put there by the kernel that made them (0: none)
    void alloc();
    static uint32_t tag(const void * y, int K, int nt) { const uint64_t a = (uintptr_t) y >> 8; return (uint32_t) (a ^ a >> 24 ^ (uint64_t) K << 11) << 8 | (uint32_t) nt | 0x80u; }
};

int * mv9_step(hipStream_t s);   // where the base of the launch numbers of a decode graph's pass is on s's card (waits for s)

// out[t][row] = W . column t, columns t0 .. nt - 1
struct Mv9Job { const DevMat * W; float * out; int64_t os; int t0; };
bool mv9_ok_q8(const DevMat & W);  // Q8_0, v4 layout, and mv_q8 adds its rows up in 8 partial sums (the same numbers)
bool mv9_ok_bf(const DevMat & W);  // BF16, the same
// nq Q8_0 matrices of one K on the q8_1 rows y (ys blocks apart) and nf BF16 matrices of one K on the fp32 rows x (xs floats
// apart) in one launch; nq + nf <= MV9_JOBS. parts 2: a row group's 8 partial sums over two blocks (0: the default).
// G9_MV9_PK16=0|1 (unset: follows auto_on — enabled for dense Q8_0 MTP verify, off elsewhere): double-rate packed-FP16 (v_pk_fma_f16) path for wide Q8_0 launches (nt >= 6).
bool mv9_pk16_on(bool auto_on = false);
void mv9(Mv9Buf & b, const Mv9Job * q, int nq, const void * y, int64_t ys, const Mv9Job * f, int nf, const float * x, int64_t xs, int nt,
         hipStream_t s, int parts = 0);

// the Q6_K lm head (K = 2048): its ROW rows repacked (lm9_pack: 64 n_rg rows, the same size), 1 to 16 columns a launch (more: two)
bool lm9_ok(const DevMat & W);
void lm9_pack(const uint8_t * src, uint8_t * dst, int64_t n_rg);
void lm9(Mv9Buf & b, const uint8_t * W, int64_t n_rg, const void * y, int64_t ys, float * out, int64_t os, int nt, hipStream_t s);

// ---- packed fp16 matvecs of the K-quants (pk16, G9_MV_PK16): Q4_K / Q5_K / Q6_K in the v4 layout, 1 to PK16_COLS columns, the
// weights read and dequantised once a launch, v_pk_fma_f16 products (two a lane and clock) with fp16 activations.
// NOT mv_q8's numbers: the activations are the fp32 rows rounded to fp16, not to q8_1, and 256 products are summed in fp16 before
// each fp32 add. A column's result depends on nothing but the column and the matrix's shape (not on the width, nor on the other
// matrices of the launch), so decode and forward_n agree bit for bit as long as both run here: it is all widths or none.
constexpr int PK16_COLS = 16;   // columns a launch (more: several launches)
constexpr int PK16_JOBS = 4;    // matrices a launch: one K, one type, one split of K
struct Pk16Job { const DevMat * W; float * out; int64_t os; };
bool pk16_on(bool mtp);              // G9_MV_PK16 = 0 / 1; unset: with an MTP head loaded (wide passes gain, a lone column loses)
bool pk16_type(const DevMat & W);    // a matrix for it, in the v4 or the ROW layout
bool pk16_ok(const DevMat & W);      // pk16_type, and in the v4 layout already
// a ROW matrix into the v4 layout, in place (the same bytes, permuted on the device); waits for s. False: it stays as it is
bool pk16_relayout(DevMat & W, DevBuf & tmp, hipStream_t s);
// out[j][t os[j] + row] = W[j] row . x[t], for n matrices of one K on nt fp32 columns, xs floats apart; the types may differ
// (the scratch belongs to s; pk16_drop frees it)
void pk16_mv(const Pk16Job * j, int n, const float * x, int64_t xs, int nt, hipStream_t s);
void pk16_drop(hipStream_t s);
#endif // G9_MV9_HOST_ONLY

} // namespace g9
