#!/usr/bin/env python3
"""tools/g9-base-test.cpp without a card: base_cache.cpp on made-up HIP calls that use plain memory. Built twice, for memory
errors and for data races. Then base_prompt_key of g9-server.cpp: a change to any file of the model gives another key."""
import os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

R = Path(__file__).resolve().parent.parent
HIP = """#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
enum hipError_t { hipSuccess = 0, hipErrorOutOfMemory = 2, hipErrorPeerAccessAlreadyEnabled = 704 };
enum hipMemcpyKind { hipMemcpyHostToHost, hipMemcpyHostToDevice, hipMemcpyDeviceToHost, hipMemcpyDeviceToDevice };
typedef struct ihipStream_t * hipStream_t;
typedef struct ihipEvent_t * hipEvent_t;
inline const char * hipGetErrorString(hipError_t) { return "error"; }
inline hipError_t hipGetLastError() { return hipSuccess; }
inline hipError_t hipGetDevice(int * d) { *d = 0; return hipSuccess; }
inline hipError_t hipSetDevice(int) { return hipSuccess; }
inline hipError_t hipMemGetInfo(size_t * f, size_t * t) { *f = *t = (size_t) 32 << 30; return hipSuccess; }
inline hipError_t hipMalloc(void ** p, size_t n) { *p = malloc(n); return *p ? hipSuccess : hipErrorOutOfMemory; }
inline hipError_t hipHostMalloc(void ** p, size_t n, unsigned = 0) { return hipMalloc(p, n); }
inline hipError_t hipFree(void * p) { free(p); return hipSuccess; }
inline hipError_t hipHostFree(void * p) { free(p); return hipSuccess; }
inline hipError_t hipMemset(void * p, int v, size_t n) { memset(p, v, n); return hipSuccess; }
inline hipError_t hipMemcpy(void * d, const void * s, size_t n, hipMemcpyKind) { memcpy(d, s, n); return hipSuccess; }
inline hipError_t hipMemcpyAsync(void * d, const void * s, size_t n, hipMemcpyKind, hipStream_t = nullptr) { memcpy(d, s, n); return hipSuccess; }
inline hipError_t hipStreamCreate(hipStream_t * s) { *s = nullptr; return hipSuccess; }
inline hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
inline hipError_t hipDeviceCanAccessPeer(int * c, int, int) { *c = 0; return hipSuccess; }
inline hipError_t hipDeviceEnablePeerAccess(int, unsigned) { return hipSuccess; }
"""
KEY = """#include <algorithm>
#include <string>
#include <vector>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <unistd.h>
#include <sys/stat.h>
struct Spec { std::string path; float scale; };
static std::vector<Spec> adapter_specs;
%s
int main(int, char ** v) { fputs(base_prompt_key(v[1], "", "", 0).c_str(), stdout); }
"""


def main():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "hip").mkdir()
        (d / "leaks").write_text("leak:Rig::Rig\n")   # the test never frees its own made-up card memory
        for n in ("hip_runtime.h", "hip_runtime_api.h"):
            (d / "hip" / n).write_text(HIP)

        def build(kind):
            exe = d / ("t-" + kind.split(",")[0])
            subprocess.run(["g++", "-std=c++17", "-O1", "-g", "-w", "-fsanitize=" + kind, "-pthread", "-I", d, "-I", R / "src/core",
                            R / "tools/g9-base-test.cpp", R / "src/core/base_cache.cpp", "-o", exe], check=True)
            r = subprocess.run([exe], capture_output=True, text=True, timeout=120, env=dict(os.environ, LSAN_OPTIONS="suppressions=%s:print_suppressions=0" % (d / "leaks")))
            return r.returncode == 0 and "BASE-FAILS=0" in r.stdout, r.stdout.count("PASS "), r.stdout + r.stderr[-3000:]
        with ThreadPoolExecutor(2) as pool:
            runs = list(pool.map(build, ("address,undefined", "thread")))
        for (ok, n, text), name in zip(runs, ("memory", "races")):
            print("PASS" if ok else "FAIL", name, n, "checks")
            if not ok:
                print(text)
        src = (R / "tools/g9-server.cpp").read_text()
        f = re.search(r"static std::string base_prompt_key\(.*?\n}\n", src, re.S).group(0)
        (d / "key.cpp").write_text(KEY % f)
        subprocess.run(["g++", "-std=c++17", "-w", d / "key.cpp", "-o", d / "key"], check=True)
        parts = [d / ("m-%05d-of-00003.gguf" % i) for i in (1, 2, 3)]
        for p in parts:
            p.write_text("a")
        key = lambda: subprocess.run([d / "key", parts[0]], capture_output=True, text=True, check=True).stdout
        seen = [key()]
        good = key() == seen[0]
        for p in parts:
            p.write_text(p.read_text() + "b")
            seen.append(key())
        good = good and len(set(seen)) == 4
        print("PASS" if good else "FAIL", "key: every file of a split model counts")
        return 0 if good and all(r[0] for r in runs) else 1


if __name__ == "__main__":
    sys.exit(main())
