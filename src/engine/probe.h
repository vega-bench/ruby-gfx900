// What a plugged-in engine is chosen by: the file's layout and the card, both without a GPU library (engine.h).
#pragma once
#include "engine.h"
#include "gguf_file.h"
#include <cstdio>
#include <cstdlib>
#include <dirent.h>
#include <fstream>
#include <sstream>

namespace g9plug {

// 16 hex digits over the architecture, its hyperparameters and every tensor's name, type, shape and place. Fine-tunes saved by the
// same tool in the same quantisation share it; another quantisation, another size or a moved tensor does not.
inline std::string layout_print(const g9::GGUFFile & f) {
    uint64_t h = 1469598103934665603ull;
    const auto add = [&](const std::string & s) { for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; } h ^= 0xff; h *= 1099511628211ull; };
    add(f.arch());
    std::vector<std::string> keys = f.keys();
    std::sort(keys.begin(), keys.end());
    for (const std::string & k : keys) if (k.compare(0, f.arch().size() + 1, f.arch() + ".") == 0) { add(k); add(f.describe(k)); }
    for (const g9::TensorInfo & t : f.tensors()) {
        add(t.name);
        std::ostringstream o;
        o << (int) t.type << ' ' << t.file << ' ' << t.offset;
        for (int64_t n : t.ne) o << ' ' << n;
        add(o.str());
    }
    char b[17];
    snprintf(b, sizeof b, "%016llx", (unsigned long long) h);
    return b;
}

// The AMD cards in the driver's order, which is HIP's; ROCR_VISIBLE_DEVICES and HIP_VISIBLE_DEVICES as lists of numbers are
// followed, any other form gives no cards. root: another place for /sys (tests).
inline std::vector<Card> list_cards(const std::string & root = "/sys") {
    const std::string base = root + "/class/kfd/kfd/topology/nodes";
    std::vector<int> nodes;
    if (DIR * d = opendir(base.c_str())) {
        while (const dirent * e = readdir(d)) if (e->d_name[0] >= '0' && e->d_name[0] <= '9') nodes.push_back(atoi(e->d_name));
        closedir(d);
    }
    std::sort(nodes.begin(), nodes.end());
    const auto number = [](const std::string & p) { std::ifstream f(p); unsigned long long v = 0; f >> v; return (size_t) v; };
    std::vector<Card> all;
    for (int n : nodes) {
        std::ifstream f(base + "/" + std::to_string(n) + "/properties");
        std::string k;
        unsigned long long v, simd = 0, ver = 0, loc = 0, dom = 0;
        while (f >> k >> v) { if (k == "simd_count") simd = v; else if (k == "gfx_target_version") ver = v; else if (k == "location_id") loc = v; else if (k == "domain") dom = v; }
        if (simd == 0 || ver == 0) continue;   // the CPU
        Card c;
        char b[64];
        snprintf(b, sizeof b, "gfx%llu%llx%llx", ver / 10000, ver / 100 % 100, ver % 100);
        c.isa = b;
        snprintf(b, sizeof b, "%04llx:%02llx:%02llx.%llu", dom, loc >> 8 & 0xff, loc >> 3 & 0x1f, loc & 7);
        c.pci = b;
        const std::string dev = root + "/bus/pci/devices/" + c.pci;
        c.vram = number(dev + "/mem_info_vram_total");
        c.vram_free = c.vram - std::min(c.vram, number(dev + "/mem_info_vram_used"));
        all.push_back(c);
    }
    for (const char * var : {"ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"}) {
        const char * e = getenv(var);
        if (!e) continue;
        std::vector<Card> some;
        std::istringstream in(e);
        for (std::string x; std::getline(in, x, ',');) {
            char * end = nullptr;
            const long i = strtol(x.c_str(), &end, 10);
            if (x.empty() || *end) return {};
            if (i < 0 || i >= (long) all.size()) break;   // as the runtimes: the list ends at the first card that is not there
            some.push_back(all[i]);
        }
        all = some;
    }
    for (size_t i = 0; i < all.size(); ++i) all[i].id = (int) i;
    return all;
}

} // namespace g9plug
