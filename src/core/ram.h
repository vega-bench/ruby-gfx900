// src/core/ram.h: is there RAM for a table that is read from the file cache? No GPU, no model.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

namespace g9 {

// "MemAvailable:  123 kB" in the text of /proc/meminfo, in bytes; -1: not there. It counts file pages that can be dropped, so a table
// that is already cached does not count against itself.
inline int64_t mem_available(const std::string & meminfo) {
    const size_t at = meminfo.find("MemAvailable:");
    long long kb = 0;
    if (at == std::string::npos || sscanf(meminfo.c_str() + at, "MemAvailable: %lld", &kb) != 1) return -1;
    return (int64_t) kb * 1024;
}

// What to tell the user when `bytes` of table do not fit `avail` with 1 GB to spare, or "". avail < 0: not known, nothing is said.
inline std::string table_ram_note(size_t bytes, int64_t avail) {
    if (avail < 0 || avail >= (int64_t) bytes + 1000000000) return "";
    char s[400];
    snprintf(s, sizeof s, "the n-gram table needs %.1f GB of RAM and %.1f GB is free, so long prompts may wait for the disk. Free some RAM, "
             "or set G9_PLE_IO=direct to read it from the SSD without filling the RAM", bytes / 1e9, avail / 1e9);
    return s;
}

// The RAM this process may still use: the machine's, and no more than its container's limit (cgroup v2).
inline int64_t ram_free() {
    auto read = [](const char * p) { std::ifstream f(p); return std::string(std::istreambuf_iterator<char>(f), {}); };
    int64_t n = mem_available(read("/proc/meminfo"));
    const std::string lim = read("/sys/fs/cgroup/memory.max");
    if (!lim.empty() && lim[0] >= '0' && lim[0] <= '9') {
        const int64_t m = std::strtoll(lim.c_str(), nullptr, 10);
        n = n < 0 ? m : std::min(n, m);
    }
    return n;
}

}   // namespace g9
