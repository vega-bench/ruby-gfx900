#!/usr/bin/env python3
"""scripts/split_mv.py [--root DIR] [--prune]: split src/kernels/mv.hip into units that compile in parallel.

Reads a tree whose mv.hip still holds every matvec kernel and rewrites it in place: the kernels move, as they are, into
mv_generic.cuh / mv_fast.cuh / mv_mmq.cuh / mv_row.cuh, mv_wide.hip and mv_ink.hip; mv/*.hip instantiate them by quant type
(UNITS below); mv.hip keeps the dispatch and calls a kernel through its shim, k_mv_x<..><<<grid, block, lds, s>>>(args) ->
mvk_x<..>(grid, block, lds, s, args). The same input gives the same output, so a tree that has moved on is split again by
running this on it, not by merging. scripts/mv_units_check.sh then compares the kernels of the two trees.

--prune  also leave out the 693 kernels no call can reach (one-column k_mv_fastn; the fused gate + up kernels at rows a
         block pick_r never returns).

It stops, before writing anything, on a block it cannot find, a kernel or launch it has no place for, or an edit that does
not match exactly once. Moved blocks that differ from the ones it was written for (f1cfe90) are listed: look at those.
"""
import argparse, hashlib, os, re, sys

K = 'src/kernels/'
RS_FOLD = 'src/models/qwen4-35b-a3b/rs_fold.inc'


def die(msg):
    sys.exit('split_mv.py: ' + msg)


# ---------------------------------------------------------------- files (line ends are kept)
class Tree:
    def __init__(self, root):
        self.root, self.text, self.crlf = root, {}, {}

    def read(self, path):
        try:
            with open(os.path.join(self.root, path), newline='') as f: s = f.read()
        except FileNotFoundError:
            die('no ' + path)
        self.crlf[path] = '\r\n' in s
        self.text[path] = s.replace('\r\n', '\n')

    def edit(self, path, old, new, soft=False):
        n = self.text[path].count(old)
        if n != 1:
            msg = '%s: %d matches, not 1, for: %s' % (path, n, old.strip().split('\n')[0])
            if not soft: die(msg)
            print('skipped (text only) ' + msg)
            return
        self.text[path] = self.text[path].replace(old, new)

    def write(self):
        for path, s in self.text.items():
            full = os.path.join(self.root, path)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, 'w', newline='\r\n' if self.crlf.get(path) else '\n') as f: f.write(s)


# ---------------------------------------------------------------- top-level blocks of a source
def strip_code(line, comment):
    """the line without comments and literals; comment: inside /* */"""
    out, i = '', 0
    while i < len(line):
        if comment:
            j = line.find('*/', i)
            if j < 0: return out, True
            comment, i = False, j + 2
        elif line.startswith('//', i): break
        elif line.startswith('/*', i): comment, i = True, i + 2
        elif line[i] in '"\'':
            q, j = line[i], i + 1
            while j < len(line) and line[j] != q: j += 2 if line[j] == '\\' else 1
            out, i = out + q + q, j + 1
        else: out, i = out + line[i], i + 1
    return out, comment


def blocks(text):
    """[(first line, end line, code)] of the definitions, declarations and directives at namespace depth. A comment directly
    above a definition belongs to it."""
    lines, res = text.split('\n'), []
    depth, start, code, comment, i = 0, None, '', False, 0
    while i < len(lines):
        ln = lines[i]
        if depth == 0 and not code.strip() and re.match(r'\s*(namespace \w+ \{|\} // namespace)', ln):
            start, code, i = None, '', i + 1
            continue
        if ln.lstrip().startswith('#') and not comment:
            j = i
            while lines[j].endswith('\\'): j += 1
            if depth == 0 and not code.strip():
                res.append((i, j + 1, '\n'.join(lines[i:j + 1])))
                start = None
            i = j + 1
            continue
        if not ln.strip() and depth == 0 and not code.strip():
            start, i = None, i + 1
            continue
        if start is None: start = i
        c, comment = strip_code(ln, comment)
        code += c + '\n'
        depth += sum(c.count(x) for x in '({[') - sum(c.count(x) for x in ')}]')
        if depth < 0: die('unbalanced brackets at line %d: %s' % (i + 1, ln))
        if depth == 0 and (c.rstrip().endswith(('}', ';')) or re.match(r'G9_\w+\(.*\)\s*$', c)):
            res.append((start, i + 1, code))
            start, code = None, ''
        i += 1
    if depth or code.strip(): die('the source ends inside a block')
    return res


class Source:
    """a source blocks are taken out of"""
    def __init__(self, tree, path):
        self.tree, self.path = tree, path
        self.lines, self.blocks, self.gone = tree.text[path].split('\n'), blocks(tree.text[path]), set()

    def find(self, what, pat, body):
        hit = [b for b in self.blocks if re.search(pat, b[2].split('{')[0]) and (not body or '{' in b[2])]
        if len(hit) != 1: die('%s: %d definitions of %s, not 1' % (self.path, len(hit), what))
        return hit[0]

    def take(self, name):
        """the definition of a function, kernel or struct"""
        a, b, _ = self.find(name, r'\bstruct %s\s*$|\b%s\(' % (name, name), True)
        self.gone.update(range(a, b))
        return self.moved(name, '\n'.join(self.lines[a:b]) + '\n')

    def take_range(self, name, first, last):
        """from the block matching first to the end of the one matching last"""
        a, b = self.find(first, first, False)[0], self.find(last, last, False)[1]
        if b <= a: die('%s: %s is not before %s' % (self.path, first, last))
        self.gone.update(range(a, b))
        return self.moved(name, '\n'.join(self.lines[a:b]) + '\n')

    def moved(self, name, text):
        if BASE.get(name) != hashlib.sha256(text.encode()).hexdigest()[:12]: CHANGED.append((name, self.path, text))
        return text

    def finish(self):
        """the rest, without double blank lines where a block was"""
        out = []
        for i, ln in enumerate(self.lines):
            if i in self.gone: continue
            if not ln.strip() and out and not out[-1].strip() and i - 1 in self.gone: continue
            out.append(ln)
        self.tree.text[self.path] = '\n'.join(out)


# ---------------------------------------------------------------- the moved blocks, as of f1cfe90
BASE = {
    'head': '80b39a2b9550', 'types': '7d54b5d231a4', 'QuadArgs': '09fc4516199b', 'block_dot': '5157e4f0bcca',
    'mv_q8_body': 'ebb6feb1af2f', 'k_mv_q8': 'e36d379546a2', 'k_mv_q8_ids': '82031ed1ae38', 'k_mv_q8_ids2': '286ebb6e1522',
    'k_mv_q8_items': 'da53d292111c', 'q8_scratch': 'c61cb66704e8', 'k_mv_fast_ids': '946c174e55b0',
    'k_mv_fast_ids2': '8cbe51a35b17', 'k_mv_fast_pair': 'e4627bc7d011', 'quad_f32': '6afb18c2e2f9',
    'k_mv_fast_quad': 'd62554a7a984', 'k_mv_fastn_items': '1b39bb276c86', 'k_mv_gate8': '1ad29ff5a73b',
    'launch_mmqk': '035c7c4c905c', 'launch_mmq': '5de71046a88b', 'k_q6_static_pair': 'c02d622557dc',
    'ink_columns': 'dc0189819d1c', 'k_ink_groups': 'c83ab86a5903', 'ink_group_limit': 'f80e51c1bc5f',
    'k_ink_plan': '98ab52c774d6', 'ink_plan_groups': '8937890d9ea2', 'k_ink_mv_pairs': '5978a8dc0e50',
    'ink_mv_grouped': '86236b8ee0c0', 'k_mv_q4kn': '39827e9f421f',
}
CHANGED = []

# ---------------------------------------------------------------- kernels left in mv.hip, kernels launched through a shim
STAY = {'k_quantize_q8_1', 'k_mv_f', 'k_mv_iq4_gu'}
SHIM = {'k_mv_q8': 'mvk_q8', 'k_mv_q8_ids': 'mvk_q8_ids', 'k_mv_q8_ids2': 'mvk_q8_ids2', 'k_mv_q8_items': 'mvk_q8_items',
        'k_mv_fast': 'mvk_fast', 'k_mv_fastn': 'mvk_fastn', 'k_mv_fast_ids': 'mvk_fast_ids', 'k_mv_fast_ids2': 'mvk_fast_ids2',
        'k_mv_fast_pair': 'mvk_fast_pair', 'k_mv_fast_quad': 'mvk_fast_quad', 'k_mv_fastn_items': 'mvk_fastn_items',
        'k_mv_gate8': 'mvk_gate8', 'k_mv_q4kn': 'mvk_q4kn', 'k_q6_static_pair': 'mvk_q6_static_pair'}
HOST = {'q8_scratch': 'mvk_q8_scratch', 'launch_mmqk': 'mvk_mmqk', 'launch_mmq': 'mvk_mmq',
        'row_launch_glu': 'mvk_row_glu', 'row_launch': 'mvk_row'}


def launches(tree, path):
    s = tree.text[path]
    def one(m):
        if m[1] in STAY: return m[0]
        if m[1] not in SHIM: die('%s launches %s, which has no shim (SHIM) and no unit (UNITS)' % (path, m[1]))
        return '%s%s(%s,%s' % (SHIM[m[1]], m[2] or '', m[3], m[4] or ' ')
    total = s.count('<<<')
    s, n = re.subn(r'\b((?:\w+::)*\w+)(<(?:[^;{}()<>]|\(\w+\))*>)?<<<(.*?)>>>\((\n)?', one, s)
    if n != total: die('%s: %d launches, %d of them readable' % (path, total, n))
    for old, new in HOST.items(): s = re.sub(r'\b%s<' % old, new + '<', s)
    code = '\n'.join(strip_code(ln, False)[0] for ln in s.split('\n'))
    for k in sorted(set(re.findall(r'\bk_\w+', code)) - STAY): die('%s still uses %s' % (path, k))
    if len(re.findall(r'\b__global__\b', code)) != sum(len(re.findall(r'\b%s\(' % k, code)) for k in STAY if path == K + 'mv.hip'):
        die('%s: a kernel this script does not know' % path)
    tree.text[path] = s


# every function that launches a matvec kernel, or asks a unit about one, loads all units first
ENTRY = ['quantize_q8_1', 'mv_q8', 'mv_f32', 'mv_q8_glu', 'mv_q8_pair', 'mv_q8_quad', 'mv_q8_items_nt', 'mv_q8_items', 'mv_mmq_items',
         'mv_iq4_gu', 'mv_q6_static_pair', 'mv_q8_ids2', 'mv_q8_gate8', 'mv_q8_ids']
ENTRY_INK = ['ink_plan_groups', 'ink_mv_grouped']
QUIET = {'mv_q8_waves', 'mv_mmq_cols', 'mv_set_mmq_k', 'mv_set_multi', 'mv_set_wide', 'mv_force_generic', 'mv_splits', 'mv_q8_glu_ok', 'mv_v4_max', 'mv_unit_add',
         'mv_units_load'}   # no kernel


def load_first(text, names, path):
    for n in names:
        text, k = re.subn(r'(?m)^((?:void|bool|int) %s\([^;{]*\) \{\n)' % n, r'\1    mv_units_load();\n', text)
        if k != 1: die('%s: %d definitions of the entry point %s, not 1' % (path, k, n))
    for n in re.findall(r'(?m)^(?:void|bool|int) ((?:mv|ink|quantize)_\w+)\([^;{]*\) \{', text):
        if n not in names and n not in QUIET: die('%s: is %s an entry point that launches (ENTRY) or not (QUIET)?' % (path, n))
    return text


# ---------------------------------------------------------------- the new sources
COMMON = r'''// Shared by the matvec units: mv.hip (the dispatch), mv_wide.hip, mv_ink.hip, mv_rs_fold.hip and the kernels by quant type in
// mv/*.hip. Not a public header: callers include mv.h.
//
// The kernels are templates over the quant type, too many for one unit to compile in reasonable time. mv.hip launches them through
// the shims below (mvk_x: the launch k_mv_x<<<grid, block, lds, s>>> as a function), which it only sees declared. Each
// is instantiated in exactly one unit (G9_INST_* in the .cuh of its family): a kernel without a unit is a link error.
// Every unit is built with -ffp-contract=off (G9_MV_UNITS in CMakeLists.txt): fast and generic kernels must give the same bits.
// Written by scripts/split_mv.py; scripts/mv_units_check.sh compares the kernels of two trees.
#pragma once
#include "common.cuh"
#include "vecdotq.cuh"
#include "mv.h"
#include "device.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace g9 {

@types@
// ---- code objects
// HIP loads a unit's code object at its first launch on a card. One unit loaded once, at the first matvec; many would load one
// by one in the middle of decode, where a queued sum can be waiting for the other card: a two-card row split with
// G9_KV_HOST=0 hung that way. mv_units_load, first in every function that launches, loads them all at the first call on a card.
void mv_unit_add(const void * kernel);
void mv_units_load();
// Never launched: mv_unit_add asks for its attributes. Its calls keep the machine code of the other kernels as it was in one unit:
// before inlining a helper, clang folds into it what every call in the unit agrees on, and one quant type's calls agree where all
// types' did not (__shfl_xor's width, the bits __vcmpne4 can get, gridDim's x or y). The results are the same without them,
// the instructions are not; scripts/mv_units_check.sh compares those.
static __global__ void k_unit(int * p, float * q, int n) {
    *p = __shfl_xor(*p, 1, n) + (int) __vcmpne4((unsigned) *p, (unsigned) n) + (int) (gridDim.x + gridDim.y);
    *q = __shfl_xor(*q, 1, n);
}
static const bool g_unit_added = (mv_unit_add((const void *) k_unit), true);

// ---- the choices of mv.hip that other units read
extern bool g_generic;               // mv_force_generic
int waves_for(const V4Layout & L);   // waves a block of a matvec; counts a tune lookup, so call it once a launch
int ids_waves(const V4Layout & L);   // and of the MoE decode kernels

// ---- shims. The parameter lists, shared by the declarations here, the definitions and the instances
#define G9_MVK_LAUNCH dim3 grid, dim3 block, size_t lds, hipStream_t s
#define G9_MVK_V4 int N, int nsb_full, int rem, int W_tail, size_t rg_bytes
#define G9_MVK_MV (G9_MVK_LAUNCH, const uint8_t * W, const block_q8_1 * y, int64_t ys, float * out, int64_t os, G9_MVK_V4, int64_t ps)
#define G9_MVK_IDS (G9_MVK_LAUNCH, const uint8_t * W, size_t mat_bytes, const int * ids, const block_q8_1 * y, int64_t yz, float * out, int64_t oz, G9_MVK_V4)
#define G9_MVK_IDS2 (G9_MVK_LAUNCH, const uint8_t * Wa, const uint8_t * Wb, size_t mat_bytes, const int * ids, int nz, const block_q8_1 * y, int64_t yz, \
                     float * oa, float * ob, int64_t oz, G9_MVK_V4)
#define G9_MVK_ITEMS (G9_MVK_LAUNCH, const uint8_t * W, size_t mat_bytes, const int2 * items, const block_q8_1 * y, int64_t ys, float * out, int64_t os, G9_MVK_V4)
#define G9_MVK_PAIR (G9_MVK_LAUNCH, const uint8_t * W0, const uint8_t * W1, const block_q8_1 * y0, const block_q8_1 * y1, float * o0, float * o1, G9_MVK_V4)
#define G9_MVK_QUAD (G9_MVK_LAUNCH, QuadArgs a, int nsb_full, int rem, int W_tail, size_t rg_bytes)
#define G9_MVK_ROW (const uint8_t * vx, const block_q8_1 * y, float * dst, int K, int N, size_t rb, int64_t ys, int64_t os, hipStream_t s)
#define G9_MVK_ROW_GLU (const uint8_t * vup, const uint8_t * vgate, const block_q8_1 * y, float * dst, int K, int N, size_t rb, hipStream_t s)
#define G9_MVK_MMQ (const DevMat & W, int nc, const int2 * it, int n, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s)

// mv_generic.cuh: any quant type
template <ggml_type T, int NT> void mvk_q8 G9_MVK_MV;
template <ggml_type T, int NT> int mvk_q8_scratch();   // k_mv_q8's scratch, bytes a lane
template <ggml_type T> void mvk_q8_ids G9_MVK_IDS;
template <ggml_type T> void mvk_q8_ids2 G9_MVK_IDS2;
template <ggml_type T, int NT> void mvk_q8_items G9_MVK_ITEMS;
void mvk_q6_static_pair(G9_MVK_LAUNCH, const uint8_t * wa, const uint8_t * wb, const int * ids, int nz, const block_q8_1 * y, float * oa, float * ob);
// mv_fast.cuh: Fast<T>::ok
@quadargs@template <ggml_type T, int NT> void mvk_fast G9_MVK_MV;
template <ggml_type T, int NT, int V> void mvk_fastn G9_MVK_MV;
template <ggml_type T> void mvk_fast_ids G9_MVK_IDS;
template <ggml_type T> void mvk_fast_ids2 G9_MVK_IDS2;
template <ggml_type T> void mvk_fast_pair G9_MVK_PAIR;
template <ggml_type T, int NT> void mvk_fast_quad G9_MVK_QUAD;
template <ggml_type T, int NT> void mvk_fastn_items G9_MVK_ITEMS;
template <ggml_type T> void mvk_gate8 G9_MVK_IDS;
// mv_wide.hip
template <int NT> void mvk_q4kn(G9_MVK_LAUNCH, const uint8_t * W, const block_q8_1 * y, int64_t ys, float * out, int64_t os, int N, int nsb, size_t rg_bytes, int64_t ps);
// mv_row.cuh: RowOk<T>::ok. False when the row is too long for the activations in registers
template <ggml_type T, int NC> bool mvk_row G9_MVK_ROW;
template <ggml_type T> bool mvk_row_glu G9_MVK_ROW_GLU;
// mv_mmq.cuh: k_mmq_items (NVFP4, Q8_0); k_mmqk_items and k_mmq_kq (the K-quants and IQ types; R11: G9_R11_PACK's layout)
template <ggml_type T> void mvk_mmq G9_MVK_MMQ;
template <ggml_type T, bool R11 = false> void mvk_mmqk G9_MVK_MMQ;

} // namespace g9
'''

GENERIC = r'''@head@#pragma once
#include "mv_common.cuh"

namespace g9 {

@block_dot@
@mv_q8_body@
@k_mv_q8@
@k_mv_q8_ids@
@k_mv_q8_ids2@
@k_mv_q8_items@
@q8_scratch@
// ---- shims (mv_common.cuh)
template <ggml_type T, int NT> void mvk_q8 G9_MVK_MV {
    k_mv_q8<T, NT><<<grid, block, lds, s>>>(W, y, ys, out, os, N, nsb_full, rem, W_tail, rg_bytes, ps);
}
template <ggml_type T, int NT> int mvk_q8_scratch() { return q8_scratch<T, NT>(); }
template <ggml_type T> void mvk_q8_ids G9_MVK_IDS {
    k_mv_q8_ids<T><<<grid, block, lds, s>>>(W, mat_bytes, ids, y, yz, out, oz, N, nsb_full, rem, W_tail, rg_bytes);
}
template <ggml_type T> void mvk_q8_ids2 G9_MVK_IDS2 {
    k_mv_q8_ids2<T><<<grid, block, lds, s>>>(Wa, Wb, mat_bytes, ids, nz, y, yz, oa, ob, oz, N, nsb_full, rem, W_tail, rg_bytes);
}
template <ggml_type T, int NT> void mvk_q8_items G9_MVK_ITEMS {
    k_mv_q8_items<T, NT><<<grid, block, lds, s>>>(W, mat_bytes, items, y, ys, out, os, N, nsb_full, rem, W_tail, rg_bytes);
}

#define G9_INST_GEN(T, NT) template void mvk_q8<T, NT> G9_MVK_MV; template int mvk_q8_scratch<T, NT>();
#define G9_INST_GEN_DENSE(T) G9_INST_GEN(T, 1) G9_INST_GEN(T, 2) G9_INST_GEN(T, 3) G9_INST_GEN(T, 4) G9_INST_GEN(T, 8)
#define G9_INST_GEN_ITEMS(T, NT) template void mvk_q8_items<T, NT> G9_MVK_ITEMS;
#define G9_INST_GEN_MOE(T) template void mvk_q8_ids<T> G9_MVK_IDS; template void mvk_q8_ids2<T> G9_MVK_IDS2; \
    G9_INST_GEN_ITEMS(T, 1) G9_INST_GEN_ITEMS(T, 2) G9_INST_GEN_ITEMS(T, 4) G9_INST_GEN_ITEMS(T, 8)

} // namespace g9
'''

FAST = r'''// The fast v4 matvecs (mv_fast.inc) and the MoE, pair and quad launches built on them, for the mv/mv_fast_*.hip units.
#pragma once
#include "mv_common.cuh"

namespace g9 {

#include "mv_fast.inc"

@k_mv_fast_ids@
@k_mv_fast_ids2@
@k_mv_fast_pair@
@quad_f32@@k_mv_fast_quad@
@k_mv_fastn_items@
@k_mv_gate8@
// ---- shims (mv_common.cuh)
template <ggml_type T, int NT> void mvk_fast G9_MVK_MV {
    k_mv_fast<T, NT><<<grid, block, lds, s>>>(W, y, ys, out, os, N, nsb_full, rem, W_tail, rg_bytes, ps);
}
template <ggml_type T, int NT, int V> void mvk_fastn G9_MVK_MV {
    k_mv_fastn<T, NT, V><<<grid, block, lds, s>>>(W, y, ys, out, os, N, nsb_full, rem, W_tail, rg_bytes, ps);
}
template <ggml_type T> void mvk_fast_ids G9_MVK_IDS {
    k_mv_fast_ids<T><<<grid, block, lds, s>>>(W, mat_bytes, ids, y, yz, out, oz, N, nsb_full, rem, W_tail, rg_bytes);
}
template <ggml_type T> void mvk_fast_ids2 G9_MVK_IDS2 {
    k_mv_fast_ids2<T><<<grid, block, lds, s>>>(Wa, Wb, mat_bytes, ids, nz, y, yz, oa, ob, oz, N, nsb_full, rem, W_tail, rg_bytes);
}
template <ggml_type T> void mvk_fast_pair G9_MVK_PAIR {
    k_mv_fast_pair<T><<<grid, block, lds, s>>>(W0, W1, y0, y1, o0, o1, N, nsb_full, rem, W_tail, rg_bytes);
}
template <ggml_type T, int NT> void mvk_fast_quad G9_MVK_QUAD {
    k_mv_fast_quad<T, NT><<<grid, block, lds, s>>>(a, nsb_full, rem, W_tail, rg_bytes);
}
template <ggml_type T, int NT> void mvk_fastn_items G9_MVK_ITEMS {
    k_mv_fastn_items<T, NT><<<grid, block, lds, s>>>(W, mat_bytes, items, y, ys, out, os, N, nsb_full, rem, W_tail, rg_bytes);
}
template <ggml_type T> void mvk_gate8 G9_MVK_IDS {
    k_mv_gate8<T><<<grid, block, lds, s>>>(W, mat_bytes, ids, y, yz, out, oz, N, nsb_full, rem, W_tail, rg_bytes);
}

#define G9_INST_FAST(T, NT) template void mvk_fast<T, NT> G9_MVK_MV;
#define G9_INST_FASTN(T, NT, V) template void mvk_fastn<T, NT, V> G9_MVK_MV;
// 1 to 4 columns: every G9_FASTN_V variant
#define G9_INST_FASTN_ALL(T, NT) G9_INST_FASTN(T, NT, 0) G9_INST_FASTN(T, NT, 1) G9_INST_FASTN(T, NT, 2) G9_INST_FASTN(T, NT, 3) G9_INST_FASTN(T, NT, 4)
#define G9_INST_FAST_DENSE(T) G9_INST_FAST(T, 1) G9_INST_FAST(T, 2) G9_INST_FAST(T, 3) G9_INST_FAST(T, 4) G9_INST_FAST(T, 8) \
    G9_INST_FASTN_ALL(T, 1) G9_INST_FASTN_ALL(T, 2) G9_INST_FASTN_ALL(T, 3) G9_INST_FASTN_ALL(T, 4) G9_INST_FASTN(T, 8, 0)
#define G9_INST_FAST_QUAD(T, NT) template void mvk_fast_quad<T, NT> G9_MVK_QUAD;
// the MoE decode launches, the prefill items, the pair and the quad
#define G9_INST_FAST_MOE(T) template void mvk_fast_ids<T> G9_MVK_IDS; template void mvk_fast_ids2<T> G9_MVK_IDS2; \
    template void mvk_fast_pair<T> G9_MVK_PAIR; template void mvk_fastn_items<T, 8> G9_MVK_ITEMS; \
    G9_INST_FAST_QUAD(T, 1) G9_INST_FAST_QUAD(T, 2) G9_INST_FAST_QUAD(T, 3) G9_INST_FAST_QUAD(T, 4) \
    G9_INST_FAST_QUAD(T, 5) G9_INST_FAST_QUAD(T, 6) G9_INST_FAST_QUAD(T, 7) G9_INST_FAST_QUAD(T, 8)
#define G9_INST_GATE8(T) template void mvk_gate8<T> G9_MVK_IDS;

} // namespace g9
'''

MMQ = r'''// The MoE prefill MMQ kernels (mv_mmq.inc, mmq_kq.inc) and their launches, for the mv/mv_mmq_*.hip units.
#pragma once
#include "mv_fast.cuh"   // mv_mmq.inc uses mv_fast.inc's helpers
#include "mv_share.h"   // launch_mmqk tries mv_mmqk_share first (G9_MMQK_SHARE)

namespace g9 {

#include "mv_mmq.inc"
#include "mmq_kq.inc"

@launch_mmqk@
@launch_mmq@
// ---- shims (mv_common.cuh)
template <ggml_type T> void mvk_mmq G9_MVK_MMQ { launch_mmq<T>(W, nc, it, n, y, ys, out, os, s); }
template <ggml_type T, bool R11> void mvk_mmqk G9_MVK_MMQ { launch_mmqk<T, R11>(W, nc, it, n, y, ys, out, os, s); }

#define G9_INST_MMQ(T) template void mvk_mmq<T> G9_MVK_MMQ;
#define G9_INST_MMQK(T, R11) template void mvk_mmqk<T, R11> G9_MVK_MMQ;

} // namespace g9
'''

ROW = r'''// The ROW layout's matvecs (mv_row.inc: kernels and launches), for the mv/mv_row_*.hip units.
#pragma once
#include "mv_common.cuh"

namespace g9 {

#include "mv_row.inc"

// ---- shims (mv_common.cuh)
template <ggml_type T, int NC> bool mvk_row G9_MVK_ROW { return row_launch<T, NC>(vx, y, dst, K, N, rb, ys, os, s); }
template <ggml_type T> bool mvk_row_glu G9_MVK_ROW_GLU { return row_launch_glu<T>(vup, vgate, y, dst, K, N, rb, s); }

#define G9_INST_ROW(T, NC) template bool mvk_row<T, NC> G9_MVK_ROW;
#define G9_INST_ROW_GLU(T) template bool mvk_row_glu<T> G9_MVK_ROW_GLU;

} // namespace g9
'''

WIDE = r'''// The two-column Q4_K kernel of mv_wide.inc (mv_q4kn).
#include "mv_fast.cuh"

namespace g9 {

@k_mv_q4kn@
template <int NT> void mvk_q4kn(G9_MVK_LAUNCH, const uint8_t * W, const block_q8_1 * y, int64_t ys, float * out, int64_t os, int N, int nsb, size_t rg_bytes, int64_t ps) {
    k_mv_q4kn<NT><<<grid, block, lds, s>>>(W, y, ys, out, os, N, nsb, rg_bytes, ps);
}
template void mvk_q4kn<2>(G9_MVK_LAUNCH, const uint8_t * W, const block_q8_1 * y, int64_t ys, float * out, int64_t os, int N, int nsb, size_t rg_bytes, int64_t ps);

} // namespace g9
'''

INK = r'''// Inkling's grouped expert matvecs (mv.h: ink_plan_groups, ink_mv_grouped), kernels and launches.
#include "mv_fast.cuh"
#include "ink_group_options.h"

namespace g9 {

@ink_columns@
@k_ink_groups@
@ink_group_limit@
@k_ink_plan@
@ink_plan_groups@
@k_ink_mv_pairs@
@ink_mv_grouped@
} // namespace g9
'''

FOLD = r'''// G9_RS_FOLD: the row split join folded into k_mv_fast (rs_fold.inc's kernel and launcher).
#include "mv_fast.cuh"

namespace g9 {

#define G9_RS_FOLD_MV_TU
#include "../models/qwen4-35b-a3b/rs_fold.inc"
#undef G9_RS_FOLD_MV_TU

} // namespace g9
'''

STATIC_PAIR = r'''
@k_q6_static_pair@void mvk_q6_static_pair(G9_MVK_LAUNCH, const uint8_t * wa, const uint8_t * wb, const int * ids, int nz, const block_q8_1 * y, float * oa, float * ob) {
    k_q6_static_pair<<<grid, block, lds, s>>>(wa, wb, ids, nz, y, oa, ob);
}
'''

# ---------------------------------------------------------------- mv/mv_<name>.hip: family, what it holds, instances
Q = lambda t: t if t.startswith('G9_') else 'GGML_TYPE_' + t


def gen(*types, dense=True, moe=True):
    return ['G9_INST_GEN_%s(%s)' % (k, Q(t)) for t in types for k, on in (('DENSE', dense), ('MOE', moe)) if on]


def fast(*types, dense=True, moe=True):
    return ['G9_INST_FAST_%s(%s)' % (k, Q(t)) for t in types for k, on in (('DENSE', dense), ('MOE', moe)) if on]


def row(t, cols, glu=True):
    r = ['G9_INST_ROW(%s, %d)' % (Q(t), c) for c in cols]
    return r + ['G9_INST_ROW_GLU(%s)' % Q(t)] if glu else r


UNITS = [
    ('generic_small', 'generic', 'the types with cheap kernels',
     gen('Q4_0', 'Q4_1', 'Q5_0', 'Q5_1', 'Q8_0') + ['G9_INST_GEN(GGML_TYPE_Q8_0, 5)', 'G9_INST_GEN(GGML_TYPE_Q8_0, 6)'] +
     gen('Q1_0', 'Q2_0', 'MXFP4', 'NVFP4', 'IQ4_NL', 'IQ4_XS')),
    ('generic_k245', 'generic', 'Q2_K, Q4_K, Q5_K', gen('Q2_K', 'Q4_K', 'Q5_K')),
    ('generic_iq1', 'generic', 'IQ1_S, IQ1_M', gen('IQ1_S', 'IQ1_M')),
    ('generic_iq2_x', 'generic', 'IQ2_XXS, IQ2_XS', gen('IQ2_XXS', 'IQ2_XS')),
    ('generic_iq2_s', 'generic', 'IQ2_S', gen('IQ2_S')),
    ('generic_iq3_s', 'generic', 'IQ3_S', gen('IQ3_S')),
    ('generic_iq3_xxs', 'generic', 'IQ3_XXS', gen('IQ3_XXS')),
    ('generic_q3_k', 'generic', 'Q3_K, dense', gen('Q3_K', moe=False)),
    ('generic_q3_k_moe', 'generic', 'Q3_K, the MoE launches', gen('Q3_K', dense=False)),
    ('generic_q6_k', 'generic', 'Q6_K, dense', gen('Q6_K', moe=False)),
    ('generic_q6_k_moe', 'generic', 'Q6_K, the MoE launches and mv_q6_static_pair\'s kernel', gen('Q6_K', dense=False)),
]
for _t in ('IQ3_XXS', 'IQ3_S', 'IQ2_S', 'IQ2_XXS', 'IQ2_XS'):
    UNITS += [('fast_' + _t.lower(), 'fast', _t + ', dense', fast(_t, moe=False)),
              ('fast_%s_moe' % _t.lower(), 'fast', _t + ', the MoE, pair and quad launches', fast(_t, dense=False))]
UNITS += [
    ('fast_wide', 'fast', '5 to 8 columns in one launch (mv_wide.inc)',
     ['G9_INST_FASTN(%s, %d, 2)' % (Q(t), n) for t in ('IQ3_XXS', 'IQ3_S', 'IQ2_XXS') for n in (5, 6, 7, 8)] + ['G9_INST_FASTN(GGML_TYPE_IQ4_XS, 5, 2)']),
    ('fast_iq4_xs', 'fast', 'IQ4_XS', fast('IQ4_XS')),
    ('fast_small', 'fast', 'Q8_0, NVFP4, IQ4_NL',
     fast('Q8_0') + ['G9_INST_%s(GGML_TYPE_Q8_0, %s)' % x for n in (5, 6) for x in (('FAST', n), ('FASTN', '%d, 0' % n))] +
     ['G9_INST_GATE8(GGML_TYPE_Q8_0)'] + fast('NVFP4') + ['G9_INST_GATE8(GGML_TYPE_NVFP4)'] + fast('IQ4_NL')),
    ('mmq_small', 'mmq', 'NVFP4, Q8_0, IQ4_XS, Q2_K, Q3_K', ['G9_INST_MMQ(GGML_TYPE_NVFP4)', 'G9_INST_MMQ(GGML_TYPE_Q8_0)', 'G9_INST_MMQK(GGML_TYPE_IQ4_XS, false)',
        'G9_INST_MMQK(GGML_TYPE_Q2_K, false)', 'G9_INST_MMQK(GGML_TYPE_Q3_K, false)']),
    ('mmq_iq3', 'mmq', 'IQ3_XXS, IQ3_S', ['G9_INST_MMQK(GGML_TYPE_IQ3_XXS, false)', 'G9_INST_MMQK(GGML_TYPE_IQ3_S, false)']),
    ('mmq_q4_k', 'mmq', 'Q4_K, plain and G9_R11_PACK', ['G9_INST_MMQK(GGML_TYPE_Q4_K, false)', 'G9_INST_MMQK(GGML_TYPE_Q4_K, true)']),
    ('mmq_q5_k', 'mmq', 'Q5_K, plain and G9_R11_PACK', ['G9_INST_MMQK(GGML_TYPE_Q5_K, false)', 'G9_INST_MMQK(GGML_TYPE_Q5_K, true)']),
    ('mmq_q6_k', 'mmq', 'Q6_K', ['G9_INST_MMQK(GGML_TYPE_Q6_K, false)']),
    ('mmq_q6_k_r11', 'mmq', 'Q6_K, G9_R11_PACK', ['G9_INST_MMQK(GGML_TYPE_Q6_K, true)']),
    ('row_iq4_nl', 'row', 'IQ4_NL, one column', row('IQ4_NL', [1])),
    ('row_iq4_xs', 'row', 'IQ4_XS, one column', row('IQ4_XS', [1])),
    ('row_r4x', 'row', 'R4X (IQ3_XXS repacked), one column', row('G9_R4X', [1])),
    ('row_r4s', 'row', 'R4S (IQ3_S repacked), one column', row('G9_R4S', [1])),
    ('row_4bit_n', 'row', 'IQ4_NL, IQ4_XS, R4X, R4S, 2 columns and more',
     row('IQ4_NL', [2, 3, 4], False) + row('IQ4_XS', [2, 3, 4, 5, 8], False) + row('G9_R4X', [2, 3, 4, 5, 8], False) + row('G9_R4S', [2, 3, 4, 5, 8], False)),
    ('row_r42', 'row', 'R42 (IQ2 repacked)', row('G9_R42', [1, 2, 3, 4])),
    ('row_r42h', 'row', 'R42H (IQ2 repacked, two scales)', row('G9_R42H', [1, 2, 3, 4])),
    ('row_q2_k', 'row', 'Q2_K', row('Q2_K', [1, 2, 3, 4, 5])),
    ('row_q3_k', 'row', 'Q3_K', row('Q3_K', [1, 2, 3, 4, 5])),
    ('row_q4_k', 'row', 'Q4_K', row('Q4_K', [1, 2, 3, 4, 5, 6])),
    ('row_q5_k', 'row', 'Q5_K', row('Q5_K', [1, 2, 3, 4, 5, 6])),
    ('row_q6_k', 'row', 'Q6_K', row('Q6_K', [1, 2, 3, 4, 5, 6])),
    ('row_iq1_s', 'row', 'IQ1_S', row('IQ1_S', [1, 2, 3, 4, 5])),
    ('row_iq2_s', 'row', 'IQ2_S', row('IQ2_S', [1, 2, 3, 4])),
    ('row_iq2_xxs', 'row', 'IQ2_XXS', row('IQ2_XXS', [1, 2, 3, 4, 5, 8])),
    ('row_iq2_xs', 'row', 'IQ2_XS', row('IQ2_XS', [1, 2, 3, 4])),
    ('row_iq3_xxs', 'row', 'IQ3_XXS', row('IQ3_XXS', [1, 2, 3, 4])),
    ('row_iq3_s', 'row', 'IQ3_S', row('IQ3_S', [1, 2, 3, 4])),
    ('row_q1_0_q2_0', 'row', 'Q1_0, Q2_0', row('Q1_0', [1, 2, 3, 4]) + row('Q2_0', [1, 2, 3, 4])),
]
FAMILY = {'generic': 'Generic v4 matvecs', 'fast': 'Fast v4 matvecs', 'mmq': 'MoE prefill MMQ', 'row': 'ROW matvecs'}

LOADER = r'''
static std::vector<const void *> & mv_units() { static std::vector<const void *> v; return v; }
void mv_unit_add(const void * kernel) { mv_units().push_back(kernel); }
void mv_units_load() {   // once a card, the current one. Asking for a kernel's attributes loads its code object; an error shows at the launch
    static std::once_flag once[64];
    int d = 0;
    if (hipGetDevice(&d) != hipSuccess) return;
    std::call_once(once[d & 63], [] {
        for (const void * k : mv_units()) { hipFuncAttributes a{}; (void) hipFuncGetAttributes(&a, k); }
    });
}
'''


def fill(template, parts):
    s = re.sub(r'@(\w+)@', lambda m: parts[m[1]], template)
    return s


def split(t):
    if K + 'mv_common.cuh' in t.text or os.path.exists(os.path.join(t.root, K, 'mv_common.cuh')): die('this tree is split already')
    for p in ('mv.hip', 'mv_wide.inc', 'mv_mmq.inc', 'mv_row.inc'): t.read(K + p)
    for p in (RS_FOLD, 'CMakeLists.txt', 'scripts/lab.sh', 'src/README.md'): t.read(p)
    M = K + 'mv.hip'

    # the kernels, out of mv.hip and mv_wide.inc
    head = re.match(r'(?://.*\n)+', t.text[M])
    if not head: die('mv.hip does not start with a comment')
    m = Source(t, M)
    p = {'head': m.moved('head', head[0])}
    p['types'] = m.take_range('types', r'^template <ggml_type T> struct QT;', r'\bload_sb\(')
    for name in ('QuadArgs', 'block_dot', 'mv_q8_body', 'k_mv_q8', 'k_mv_q8_ids', 'k_mv_q8_ids2', 'k_mv_q8_items', 'q8_scratch', 'k_mv_fast_ids',
                 'k_mv_fast_ids2', 'k_mv_fast_pair', 'quad_f32', 'k_mv_fast_quad', 'k_mv_fastn_items', 'k_mv_gate8', 'launch_mmqk', 'launch_mmq',
                 'k_q6_static_pair', 'ink_columns', 'k_ink_groups', 'ink_group_limit', 'k_ink_plan', 'ink_plan_groups', 'k_ink_mv_pairs',
                 'ink_mv_grouped'):
        p[name] = m.take(name)
    m.finish()
    w = Source(t, K + 'mv_wide.inc')
    p['k_mv_q4kn'] = w.take('k_mv_q4kn')
    w.finish()
    p['quadargs'] = p['QuadArgs']

    # mv.hip: the dispatch
    t.edit(M, head[0], '''// The matvecs' dispatch: layouts, the tune table, which kernel runs and with how many waves. The kernels are in mv_generic.cuh,
// mv_fast.cuh, mv_mmq.cuh and mv_row.cuh, built by quant type in mv/*.hip and launched here through the shims of mv_common.cuh.
// Only the q8_1 quantiser and the fp32 matvecs are compiled in this unit.
''')
    t.edit(M, '#include "common.cuh"\n#include "vecdotq.cuh"\n#include "mv.h"\n', '#include "mv_common.cuh"\n')
    t.edit(M, '#include "ink_group_options.h"\n', '')
    t.edit(M, '#include <cstring>\n', '#include <cstring>\n#include <mutex>\n')
    t.edit(M, '#include <unordered_map>\n', '#include <unordered_map>\n#include <vector>\n')
    t.edit(M, '#include "mv_fast.inc"\n#include "mv_mmq.inc"\n#include "mmq_kq.inc"\n#include "mv_row.inc"\n',
           '// only which types they cover (Fast<T>::ok, RowOk<T>::ok, the R4 types): launch through mvk_*, a kernel named here is built again\n'
           '#include "mv_fast.inc"\n#include "mv_row.inc"\n')
    t.edit(M, 'static bool g_generic = ', 'bool g_generic = ')
    t.edit(M, 'static int waves_for(const V4Layout & L) {', 'int waves_for(const V4Layout & L) {')
    t.edit(M, 'static int ids_waves(const V4Layout & L);\n\n', '')
    t.edit(M, 'static int ids_waves(const V4Layout & L) {', 'int ids_waves(const V4Layout & L) {')
    t.edit(M, '#define G9_RS_FOLD_MV_TU\n#include "../models/qwen4-35b-a3b/rs_fold.inc"   // G9_RS_FOLD: the row split join folded into k_mv_fast\n'
              '#undef G9_RS_FOLD_MV_TU\n\n', '')
    launches(t, M)
    launches(t, K + 'mv_wide.inc')
    t.text[M] = load_first(t.text[M], ENTRY, M)
    t.edit(M, '\nvoid quantize_q8_1(', LOADER + '\nvoid quantize_q8_1(')
    t.edit(K + 'mv_wide.inc', 'static bool mv_q4kn(', '// two columns of a v4 Q4_K matrix, the weights decoded once (mv_wide.hip)\nstatic bool mv_q4kn(')

    # the new sources
    p['ink_plan_groups'] = load_first(p['ink_plan_groups'], ENTRY_INK[:1], 'mv_ink.hip')
    p['ink_mv_grouped'] = load_first(p['ink_mv_grouped'], ENTRY_INK[1:], 'mv_ink.hip')
    for name, s in (('mv_common.cuh', COMMON), ('mv_generic.cuh', GENERIC), ('mv_fast.cuh', FAST), ('mv_mmq.cuh', MMQ), ('mv_row.cuh', ROW),
                    ('mv_wide.hip', WIDE), ('mv_ink.hip', INK), ('mv_rs_fold.hip', FOLD)):
        t.text[K + name] = fill(s, p)
    for name, fam, what, inst in UNITS:
        s = '// %s: %s\n#include "../mv_%s.cuh"\n' % (FAMILY[fam], what, fam)
        more = ''
        if name == 'generic_q6_k_moe': s, more = s + '#include "ids2_static.h"\n', fill(STATIC_PAIR, p)
        t.text['%smv/mv_%s.hip' % (K, name)] = s + '\nnamespace g9 {\n' + '\n'.join(inst) + '\n' + more + '} // namespace g9\n'

    # mv_mmq.inc is now in several units; rs_fold.inc's launcher is an entry point
    t.edit(K + 'mv_mmq.inc', 'Included by mv.hip after mv_fast.inc (uses its helpers).', 'Included by mv_mmq.cuh after mv_fast.inc (uses its helpers).')
    for ty in ('IQ3_XXS', 'IQ3_S'):
        t.edit(K + 'mv_mmq.inc', 'template <> constexpr int mmqk_lds<GGML_TYPE_%s>' % ty, 'template <> inline constexpr int mmqk_lds<GGML_TYPE_%s>' % ty)
    # the 2 to 8-column instances must not build the one-column kernels too: those are in another unit for some types
    R = K + 'mv_row.inc'
    t.edit(R, '        if (NC > 1) {   // fork: 2 rows', '        if constexpr (NC > 1) {   // fork: 2 rows')
    one = re.search(r'            return row_launch1<T, NC, false, 2>\(.*\n        \}\n((?:        .*\n)+?)    \}\n\}\n', t.text[R])
    if not one or 'const int r = row_r_override()' not in one[1]: die('%s: row_launch does not end as expected' % R)
    t.edit(R, '        }\n' + one[1], '        } else {\n' + re.sub(r'(?m)^', '    ', one[1][:-1]) + '\n        }\n')
    t.edit(RS_FOLD, 'const RsFoldArgs & J, hipStream_t s) {\n    switch (W.L.type) {\n', 'const RsFoldArgs & J, hipStream_t s) {\n    mv_units_load();\n    switch (W.L.type) {\n')
    t.edit(RS_FOLD, 'Included twice: by src/kernels/mv.hip (', 'Included twice: by src/kernels/mv_rs_fold.hip (', soft=True)
    t.edit(RS_FOLD, 'device side (mv.hip)', 'device side (mv_rs_fold.hip)', soft=True)

    # the build
    C, names, lines, ln = 'CMakeLists.txt', [u[0] for u in UNITS], [], '   '
    for n in names:
        if len(ln) + len(n) > 118: lines.append(ln); ln = '   '
        ln += ' ' + n
    lines.append(ln)
    t.edit(C, ' src/kernels/mv.hip src/kernels/gemm.hip', ' src/kernels/gemm.hip')
    t.edit(C, 'list(APPEND G9_SOURCES src/kernels/mv_r19.hip)\n',
           '# the matvecs: mv.hip (the dispatch) and their kernels by family and quant type, so that they compile in parallel. A kernel is\n'
           '# instantiated in exactly one of these (src/kernels/mv_common.cuh).\n'
           'set(G9_MV_UNITS src/kernels/mv.hip src/kernels/mv_wide.hip src/kernels/mv_ink.hip src/kernels/mv_rs_fold.hip)\nforeach(u\n' +
           '\n'.join(lines) + ')\n    list(APPEND G9_MV_UNITS src/kernels/mv/mv_${u}.hip)\nendforeach()\nlist(APPEND G9_SOURCES ${G9_MV_UNITS})\n'
           'list(APPEND G9_SOURCES src/kernels/mv_r19.hip)\n')
    t.edit(C, 'set_source_files_properties(src/kernels/mv.hip PROPERTIES', 'set_source_files_properties(${G9_MV_UNITS} PROPERTIES')

    t.edit('scripts/lab.sh', '#                                      Rebuilding an engine source unchanged gives the no-op swap (swapall OUT.co).\n',
           '#                                      Rebuilding an engine source unchanged gives the no-op swap (swapall OUT.co).\n'
           '#                                      The matvec kernels are in src/kernels/mv/*.hip (by type), mv_wide.hip, mv_ink.hip and\n'
           '#                                      mv_rs_fold.hip; mv.hip itself has only the q8_1 quantiser and the fp32 matvecs.\n', soft=True)
    t.edit('src/README.md', '(`mv.hip`, `mv_row.inc`, `mv_fast.inc`)', '(`mv.hip` picks and launches them; `mv_row.inc`, `mv_fast.inc`, `mv_generic.cuh`, built by type in `mv/`)', soft=True)


def prune(t):
    # one column always runs k_mv_fast
    t.edit(K + 'mv.hip', '            else {\n#define G9_FN(V)', '            else if constexpr (NT > 1) {\n#define G9_FN(V)')
    t.edit(K + 'mv_fast.cuh', '    G9_INST_FASTN_ALL(T, 1) G9_INST_FASTN_ALL(T, 2)', '    G9_INST_FASTN_ALL(T, 2)')
    t.edit(K + 'mv_fast.cuh', '// 1 to 4 columns: every', '// 2 to 4 columns (one is k_mv_fast): every')
    # the fused gate + up kernel: only the rows a block pick_r returns
    R = K + 'mv_row.inc'
    t.edit(R, 'static int pick_r(', 'static constexpr int pick_r(')
    t.edit(R, '    if (cpt * NC > 8) return false;\n    const int tpb', '    if (cpt * NC > 8) return false;\n'
              '    constexpr bool c1 = GATE && R > 2;   // gate + up: pick_r gives more than 2 rows only up to K 8192, one chunk a thread\n'
              '    if (c1 && cpt > 1) return false;\n    const int tpb')
    for case, c in (('case 2: if constexpr (NC <= 4', 2), ('case 3: if constexpr (NC <= 2', 3), ('default: if constexpr (NC <= 2', 4)):
        t.edit(R, case + ' && !(R == 8 && NC > 1)) { G9_L1(%d); }' % c, case + ' && !(R == 8 && NC > 1) && !c1) { G9_L1(%d); }' % c)
    t.edit(R, '''        const int r = fk::pick_r(T, true, false, K, N);
        switch (r) {
            case 8: return row_launch1<T, 1, true, 8>(vup, vgate, y, dst, K, N, rb, K / 32, N, s);
            case 4: return row_launch1<T, 1, true, 4>(vup, vgate, y, dst, K, N, rb, K / 32, N, s);
            case 3: return row_launch1<T, 1, true, 3>(vup, vgate, y, dst, K, N, rb, K / 32, N, s);
            default: return row_launch1<T, 1, true, 2>(vup, vgate, y, dst, K, N, rb, K / 32, N, s);
        }
''', '''        constexpr int R = fk::pick_r(T, true, false, 8192, 1 << 30);   // the type's rows a block; few rows or a long K: 2
        if constexpr (R != 2)
            if (fk::pick_r(T, true, false, K, N) == R) return row_launch1<T, 1, true, R>(vup, vgate, y, dst, K, N, rb, K / 32, N, s);
        return row_launch1<T, 1, true, 2>(vup, vgate, y, dst, K, N, rb, K / 32, N, s);
''')


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--root', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    a.add_argument('--prune', action='store_true')
    a = a.parse_args()
    t = Tree(a.root)
    split(t)
    if a.prune: prune(t)
    t.write()
    print('%d units' % (len(UNITS) + 4))
    for name, path, text in CHANGED:
        print('not as in f1cfe90: %s (%s) %s' % (name, path, hashlib.sha256(text.encode()).hexdigest()[:12]))


if __name__ == '__main__':
    main()
