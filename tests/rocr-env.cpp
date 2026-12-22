// CPU-only probe. Link with --wrap=fopen and the checkpoint test's HIP shim.
#include "device.h"

extern "C" FILE * __real_fopen(const char *, const char *);
extern "C" FILE * __wrap_fopen(const char * path, const char * mode) {
    if (!std::strcmp(path, "/proc/self/maps")) {
        const char * maps = std::getenv("TEST_ROCR_MAPS");
        if (!maps) return nullptr;
        static char contents[4096];
        std::snprintf(contents, sizeof contents, "%s\n", maps);
        return fmemopen(contents, std::strlen(contents), "r");
    }
    constexpr const char * drm = "/sys/class/drm/card";
    if (!std::strncmp(path, drm, std::strlen(drm))) {
        const char * room = std::getenv("TEST_GTT_ROOM");
        if (!room || std::strcmp(path, "/sys/class/drm/card0/device/mem_info_gtt_total")) return nullptr;
        return fmemopen(const_cast<char *>(room), std::strlen(room), "r");
    }
    return __real_fopen(path, mode);
}

int main() {
    for (const char * name : {"HSA_USERPTR_FOR_PAGED_MEM", "HSA_SVM_FOR_PAGED_MEM", "GPU_FORCE_BLIT_COPY_SIZE"}) {
        const char * value = std::getenv(name);
        std::printf("%s=%s\n", name, value ? value : "<unset>");
    }
}
