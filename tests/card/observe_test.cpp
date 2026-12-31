// A stand-in for libamdhip64 (-DSTUB) and a program that launches through it: tests observe.cpp without a GPU.
#include <unistd.h>
#include <hip/hip_runtime_api.h>
#undef hipLaunchKernel
#undef hipLaunchKernel_spt
#undef hipGraphLaunch
#ifdef STUB
extern "C" {
hipError_t hipLaunchKernel(const void * f, dim3, dim3, void **, size_t, hipStream_t) { return f == (const void *) 9 ? hipErrorInvalidValue : hipSuccess; }
hipError_t hipLaunchKernel_spt(const void *, dim3, dim3, void **, size_t, hipStream_t) { return hipSuccess; }
hipError_t hipGraphLaunch(hipGraphExec_t, hipStream_t) { return hipSuccess; }
const char * hipKernelNameRefByPtr(const void * f, hipStream_t) { return f == (const void *) 1 ? "_ZN2g93k_aILi3EEEvPi" : f == (const void *) 2 ? "k_plain" : "k_failed"; }
}
#else
extern "C" { hipError_t hipLaunchKernel(const void *, dim3, dim3, void **, size_t, hipStream_t); hipError_t hipLaunchKernel_spt(const void *, dim3, dim3, void **, size_t, hipStream_t); hipError_t hipGraphLaunch(hipGraphExec_t, hipStream_t); }
int main() {
    const dim3 b(1);
    for (int x : {4, 4}) hipLaunchKernel((const void *) 1, dim3(x), b, nullptr, 0, nullptr);
    hipLaunchKernel_spt((const void *) 1, dim3(5, 2), b, nullptr, 0, nullptr);
    hipLaunchKernel((const void *) 2, dim3(7), b, nullptr, 0, nullptr);
    if (hipLaunchKernel((const void *) 9, dim3(1), b, nullptr, 0, nullptr) == hipSuccess) return 1;   // a failed launch is not counted
    for (int i = 0; i < 2; ++i) hipGraphLaunch(nullptr, nullptr);
    _exit(0);                                                                                        // no destructors, as after a kill
}
#endif
