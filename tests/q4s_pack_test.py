#!/usr/bin/env python3
"""CPU test for k_q4s; no ROCm or GPU required.

Run from the repository root:
    python3 tests/q4s_pack_test.py
    python3 tests/q4s_pack_test.py --self-test   # must exit 1

The runner reads src/kernels/gemm.hip, extracts the unmodified k_q4s template,
and compiles it with small CPU definitions for the HIP types and intrinsics it
uses. It does not compile or execute the rest of gemm.hip. The independent
reference below follows ggml-common.h's block_q4_K/block_q5_K layouts and
ggml-quants.c's get_scale_min_k4/dequantize_row_q4_K/dequantize_row_q5_K.

What this proves: for the supplied synthetic v4 matrices, every thread position
of k_q4s produces the ggml quant values and mins, and the D/D_next words follow
the consumer contract documented in mmq_sg_asm.py. D=0 is covered at the start,
in the middle, consecutively, and at the end, and matrices that start inside a group. What it does not prove: gfx906
code generation, coalescing, launch bounds, or numerical results on an MI50.

Only Python's standard library and a host C++20 compiler are required.
"""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


CPP = r'''
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using ggml_type = int;
#define GGML_TYPE_Q4_K 14
#define GGML_TYPE_Q5_K 15
#define __global__
#define __launch_bounds__(x)
#define __restrict__
#define __host__
#define __device__

struct dim3 { uint32_t x, y, z; };
static dim3 blockIdx, threadIdx;
struct int4 { int x, y, z, w; };
struct float4 { float x, y, z, w; };
static int4 make_int4(int x, int y, int z, int w) { return {x,y,z,w}; }
static float4 make_float4(float x, float y, float z, float w) { return {x,y,z,w}; }
struct __half_raw { uint16_t x; };
struct __half {
    uint16_t x;
    explicit __half(__half_raw r) : x(r.x) {}
};
static float __half2float(__half h) {
    uint32_t sign = uint32_t(h.x & 0x8000) << 16;
    uint32_t exp = (h.x >> 10) & 31, mant = h.x & 1023;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            int e = -14;
            while ((mant & 1024) == 0) { mant <<= 1; --e; }
            mant &= 1023;
            bits = sign | uint32_t(e + 127) << 23 | mant << 13;
        }
    } else if (exp == 31) bits = sign | 0x7f800000u | mant << 13;
    else bits = sign | (exp + 112) << 23 | mant << 13;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}
static uint16_t float2half(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000;
    int exp = int((bits >> 23) & 255) - 127 + 15;
    uint32_t mant = bits & 0x7fffff;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x800000;
        uint32_t shift = uint32_t(14 - exp);
        uint32_t half = mant >> shift;
        if ((mant >> (shift - 1)) & 1) ++half;
        return uint16_t(sign | half);
    }
    if (exp >= 31) return uint16_t(sign | 0x7c00);
    uint32_t half = (uint32_t(exp) << 10) | (mant >> 13);
    if (mant & 0x1000) ++half;
    return uint16_t(sign | half);
}
static uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u,&f,4); return u; }

// Extracted verbatim from src/kernels/gemm.hip by q4s_pack_test.py.
@@KERNEL@@

struct Block {
    std::array<uint8_t, 144> q4{};
    std::array<uint8_t, 176> q5{};
    uint16_t d = 0, dmin = 0;
};

static uint16_t load16(const uint8_t *p) {
    uint16_t v;
    std::memcpy(&v,p,2);
    return v;
}
static void store16(uint8_t *p, uint16_t v) { std::memcpy(p,&v,2); }

// Independent reference: ggml field offsets, not the packer's word formulas.
static void scale_min_k4(int j, const uint8_t *q, unsigned &s, unsigned &m) {
    if (j < 4) { s = q[j] & 63; m = q[j+4] & 63; }
    else {
        s = (q[j+4] & 15) | ((q[j-4] >> 6) << 4);
        m = (q[j+4] >> 4) | ((q[j] >> 6) << 4);
    }
}

static void reference(const std::vector<Block> &blocks, bool q5,
                      std::vector<unsigned> &quants, std::vector<float> &mins,
                      std::vector<uint32_t> &ratios) {
    const int nb = int(blocks.size());
    quants.assign(size_t(nb) * 256, 0);
    mins.assign(size_t(nb) * 8, 0);
    ratios.assign(nb, 0);
    std::vector<float> ds(nb);
    for (int b = 0; b < nb; ++b) {
        const uint8_t *p = q5 ? blocks[b].q5.data() : blocks[b].q4.data();
        ds[b] = __half2float(__half(__half_raw{load16(p)}));
        const float dmin = __half2float(__half(__half_raw{load16(p+2)}));
        const uint8_t *scales = p + 4;
        const uint8_t *qs = p + (q5 ? 48 : 16);
        const uint8_t *qh = p + 16;
        for (int j = 0; j < 8; ++j) {
            unsigned s, m;
            scale_min_k4(j, scales, s, m);
            mins[b*8+j] = -(dmin * float(m));
            for (int l = 0; l < 32; ++l) {
                unsigned q = (j & 1) ? (qs[(j/2)*32+l] >> 4) : (qs[(j/2)*32+l] & 15);
                if (q5) q |= ((qh[l] >> (2*(j/2) + (j&1))) & 1) << 4;
                quants[size_t(b)*256 + size_t(j)*32 + l] = q;
            }
        }
    }
    for (int b = 0; b < nb; ++b) {
        float d = ds[b];
        if (d == 0.0f) {
            for (int j = b-1; j >= 0 && d == 0.0f; --j) d = ds[j];
            if (d == 0.0f) d = 1.0f;
        }
        float r = d;
        if (b+1 < nb) r = ds[b+1] != 0.0f ? d / ds[b+1] : 1.0f;
        ratios[b] = __float_as_uint(r);
    }
}

static uint32_t load32(const uint8_t *p) { uint32_t v; std::memcpy(&v,p,4); return v; }

static int failures = 0;
static void check(bool ok, const std::string &msg) {
    if (!ok) { if (failures++ < 12) std::fprintf(stderr,"FAIL %s\n",msg.c_str()); }
}

// c0: the matrix's first row in a group of several matrices (k_q4s's c)
static void run_case(bool q5, int rows, int nb, int zero_mode, int seed, int c0 = 0) {
    const int W = q5 ? 44 : 36;
    const size_t sb_bytes = size_t(W) * 256;
    const int groups = (rows + 63) / 64;
    const size_t mat_bytes = size_t(groups) * nb * sb_bytes;
    std::vector<uint8_t> mat(mat_bytes, 0xa5);
    std::vector<Block> blocks(size_t(rows) * nb);
    uint32_t rng = uint32_t(seed);
    auto rnd = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };

    // Construct canonical ggml blocks, then place each field into the transposed
    // v4 source words read by k_q4s. No output-layout formula is used here.
    for (int n = 0; n < rows; ++n) for (int b = 0; b < nb; ++b) {
        Block &blk = blocks[size_t(n)*nb+b];
        uint8_t *p = q5 ? blk.q5.data() : blk.q4.data();
        for (size_t i = 4; i < (q5 ? blk.q5.size() : blk.q4.size()); ++i) p[i] = uint8_t(rnd());
        // Keep all six-bit fields legal while retaining high-bit patterns.
        for (int j = 0; j < 4; ++j) {
            p[4+j] = (p[4+j] & 0xc0) | (rnd() & 63);
            p[8+j] = (p[8+j] & 0xc0) | (rnd() & 63);
        }
        for (int j = 4; j < 8; ++j) p[4+j] = uint8_t(rnd());
        float d = 0.25f + float((rnd() % 80)) / 32.0f;
        float dm = 0.03125f + float((rnd() % 32)) / 128.0f;
        bool zero = zero_mode == 1 ? b == 0 : zero_mode == 2 ? (b == nb/2) :
                    zero_mode == 3 ? (b >= 1 && b <= 2 && nb >= 4) :
                    zero_mode == 4 ? b == nb-1 : false;
        if (zero) d = 0.0f;
        store16(p, float2half(d));
        store16(p+2, float2half(dm));
        const int rg = n / 64, lane = n % 64;
        uint8_t *src = mat.data() + (size_t(rg)*nb+b)*sb_bytes;
        // v4 stores one 16-byte vector per lane per group of four words:
        // word q for lane l resides at q/4*1024 + l*16 + (q%4)*4.
        for (int q = 0; q < W; ++q)
            std::memcpy(src + (q/4)*1024 + lane*16 + (q%4)*4, p+q*4, 4);
    }

    std::vector<uint8_t> packed(size_t((c0 + rows + 63) / 64) * nb * 4 * 4352, 0xcd);
    std::vector<float> wm(size_t(c0 + rows) * nb * 8, -777.0f);
    const int threads = groups * nb * 64;
    for (int i = 0; i < threads; ++i) {
        blockIdx = {uint32_t(i/256),0,0}; threadIdx = {uint32_t(i%256),0,0};
        if (q5) k_q4s<GGML_TYPE_Q5_K>(mat.data(),rows,nb*256,sb_bytes*nb,c0,wm.data(),packed.data());
        else k_q4s<GGML_TYPE_Q4_K>(mat.data(),rows,nb*256,sb_bytes*nb,c0,wm.data(),packed.data());
    }

    for (int i = 0; i < c0 * nb * 8; ++i) check(wm[i] == -777.0f, "a row before the offset was written");
    for (int n = 0; n < rows; ++n) {
        std::vector<Block> rowblocks(blocks.begin()+size_t(n)*nb,blocks.begin()+size_t(n+1)*nb);
        std::vector<unsigned> rq; std::vector<float> rm; std::vector<uint32_t> rr;
        reference(rowblocks,q5,rq,rm,rr);
        const int d = c0 + n;   // the destination row
        for (int b = 0; b < nb; ++b) {
            for (int j = 0; j < 8; ++j)
                check(wm[(size_t(d)*nb+b)*8+j] == rm[b*8+j],"wm32 min mismatch");
            for (int h = 0; h < 4; ++h) {
                const size_t rec = (size_t(d)/64*nb+b)*4+h;
                const uint8_t *o = packed.data() + rec*4352 + (d%64)*16;
                // Each 1024-byte plane is one int4 per lane. Within a plane,
                // the four dwords contain consecutive groups of four quants.
                for (int j = 0; j < 64; ++j) {
                    int plane = j / 16, within = j % 16;
                    uint32_t word = load32(o+plane*1024+(within/4)*4);
                    unsigned got = (word >> (8*(within%4))) & 255;
                    unsigned want = rq[size_t(b)*256+size_t(2*h)*32+j];
                    check(got == want,"quant mismatch q5="+std::to_string(q5)+" n="+std::to_string(n)+" b="+std::to_string(b)+" h="+std::to_string(h)+" j="+std::to_string(j)+" got="+std::to_string(got)+" want="+std::to_string(want));
                }
                uint32_t tail = load32(packed.data()+rec*4352+4096+(d%64)*4);
                unsigned s0,s1,m0,m1;
                const uint8_t *p = q5 ? rowblocks[b].q5.data() : rowblocks[b].q4.data();
                scale_min_k4(2*h,p+4,s0,m0); scale_min_k4(2*h+1,p+4,s1,m1);
                uint32_t scales = s0 | (s1<<8);
                uint32_t want = h==0 || h==1 ? scales :
                    h==2 ? (scales&0xffff) | (rr[b]<<16) :
                    ((scales&0xffff)<<16) | (rr[b]>>16);
                const uint16_t draw = load16(p);
                if ((draw&0x7fff)==0) want = h<2 ? 0 : (h==2 ? uint32_t(rr[b])<<16 : rr[b]>>16);
                check(tail==want,"tail/scales/ratio mismatch q5="+std::to_string(q5)+" n="+std::to_string(n)+" b="+std::to_string(b)+" h="+std::to_string(h));
            }
        }
    }
}

int main() {
    for (bool q5 : {false,true}) {
        run_case(q5,64,4,0,11);
        run_case(q5,65,4,1,12); // D=0 at start; also exercises partial row group
        run_case(q5,64,5,2,13); // D=0 in middle
        run_case(q5,64,5,3,14); // consecutive D=0
        run_case(q5,64,4,4,15); // D=0 at end
        run_case(q5,64,1,1,16); // sole D=0: fallback D=1 and final ratio D
        run_case(q5,64,4,0,17,128); // second matrix of a group
        run_case(q5,70,4,2,18,10);  // an offset that is no multiple of 64
    }
    if (failures) { std::fprintf(stderr,"%d checks failed\n",failures); return 1; }
    std::puts("PASS q4s: Q4_K/Q5_K, quants, scales, mins, D/D_next, D=0 positions, partial row group");
    return 0;
}
'''


def extract_kernel(source: str) -> str:
    start = source.index("template <ggml_type T>\n__global__ void __launch_bounds__(256) k_q4s")
    next_kernel = source.index("\n// q4s activations:", start)
    kernel = source[start:next_kernel]
    # CPU execution supplies one thread at a time; no GPU launcher is included.
    return kernel


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true", help="inject a packer bug; expected exit 1")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source_path = root / "src/kernels/gemm.hip"
    source = source_path.read_text()
    kernel = extract_kernel(source)
    if args.self_test:
        old = "q[j] = v & 0x0F0F0F0F; q[8 + j] = (v >> 4) & 0x0F0F0F0F;"
        new = "q[j] = v & 0x0F0F0F0E; q[8 + j] = (v >> 4) & 0x0F0F0F0F;"
        if old not in kernel:
            print("counterprobe could not locate pack expression", file=sys.stderr)
            return 2
        kernel = kernel.replace(old, new, 1)
    cxx = shutil.which(os.environ.get("CXX", "g++")) or shutil.which("clang++")
    if not cxx:
        print("no host C++ compiler found", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory(prefix="q4s-pack-") as tmp:
        tmp_path = Path(tmp)
        cpp = tmp_path / "q4s_pack_test.cpp"
        exe = tmp_path / "q4s_pack_test"
        cpp.write_text(CPP.replace("@@KERNEL@@", kernel))
        build = subprocess.run([cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Wno-unknown-pragmas", str(cpp), "-o", str(exe)])
        if build.returncode:
            return build.returncode
        result = subprocess.run([str(exe)])
        if args.self_test:
            if result.returncode == 1:
                print("COUNTERPROBE PASS: intentional quant-bit bug detected; exit 1")
                return 1
            print("COUNTERPROBE FAIL: intentional bug was not detected", file=sys.stderr)
            return 2
        return result.returncode


if __name__ == "__main__":
    sys.exit(main())
