// CPU stand-in for the few HIP calls CheckpointStore makes, so g9-ckpt-image-test runs the real store on a machine
// without a GPU ("device" and pinned host memory are both malloc; copies are synchronous memcpy, on a stream of its own they
// happen as late as they can: when it is synchronized).
#pragma once
#include <cstdlib>
#include <cstring>
#include <cstddef>
#include <functional>
#include <vector>
typedef int hipError_t;
struct ShimStream { std::vector<std::function<void()>> todo; };
typedef ShimStream * hipStream_t;
typedef void * hipDeviceptr_t;
enum { hipSuccess = 0, hipErrorOutOfMemory = 2 };
typedef enum { hipMemcpyHostToHost, hipMemcpyHostToDevice, hipMemcpyDeviceToHost, hipMemcpyDeviceToDevice, hipMemcpyDefault } hipMemcpyKind;
inline const char * hipGetErrorString(hipError_t) { return "shim error"; }
inline hipError_t hipGetLastError() { return hipSuccess; }
inline hipError_t hipMalloc(void ** p, size_t n) { *p = malloc(n); return *p ? hipSuccess : hipErrorOutOfMemory; }
inline hipError_t hipFree(void * p) { free(p); return hipSuccess; }
inline int g_shim_host_allocs = 0, g_shim_host_frees = 0, g_shim_host_fail = 0;   // calls; fail: refuse that many next pins
inline hipError_t hipHostMalloc(void ** p, size_t n, unsigned = 0) {
    if (g_shim_host_fail > 0) { --g_shim_host_fail; *p = nullptr; return hipErrorOutOfMemory; }
    ++g_shim_host_allocs; *p = malloc(n); return *p ? hipSuccess : hipErrorOutOfMemory;
}
inline hipError_t hipHostFree(void * p) { ++g_shim_host_frees; free(p); return hipSuccess; }
inline hipError_t hipMemcpyAsync(void * d, const void * s, size_t n, hipMemcpyKind, hipStream_t st = nullptr) {
    if (st) st->todo.push_back([=] { memcpy(d, s, n); }); else memcpy(d, s, n);
    return hipSuccess;
}
inline hipError_t hipMemcpy(void * d, const void * s, size_t n, hipMemcpyKind) { memcpy(d, s, n); return hipSuccess; }
inline hipError_t hipStreamCreate(hipStream_t * s) { *s = new ShimStream; return hipSuccess; }
inline hipError_t hipStreamDestroy(hipStream_t s) { delete s; return hipSuccess; }
inline hipError_t hipStreamSynchronize(hipStream_t s) { if (s) { for (auto & f : s->todo) f(); s->todo.clear(); } return hipSuccess; }
inline hipError_t hipMemsetD32(hipDeviceptr_t d, int v, size_t n) { for (size_t i = 0; i < n; ++i) ((int *) d)[i] = v; return hipSuccess; }
inline hipError_t hipMemGetInfo(size_t * avail, size_t * total) { *avail = *total = (size_t) 32 << 30; return hipSuccess; }
inline hipError_t hipDeviceSynchronize() { return hipSuccess; }
