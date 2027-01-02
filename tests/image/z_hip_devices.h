#pragma once
#include <array>
#include <stdexcept>
#include <string>
#include <string_view>

namespace g9image::z::hybrid {
// Pure policy. No HIP calls, environment lookups or implicit ordinal fallback.
struct DeviceIdentity {
    std::string address;
    std::string architecture;
};

inline std::string canonical_bdf(std::string_view address) {
    if (address.size() != 12 || address[4] != ':' || address[7] != ':' || address[10] != '.')
        throw std::invalid_argument("expected PCI domain:bus:slot.function");
    std::string result(address);
    for (size_t i = 0; i < result.size(); ++i) {
        if (i == 4 || i == 7 || i == 10) continue;
        char &c = result[i];
        if (c >= 'A' && c <= 'F') c += 'a' - 'A';
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
            throw std::invalid_argument("invalid PCI digit");
    }
    if (result[8] > '1' || result[11] > '7')
        throw std::invalid_argument("invalid PCI slot or function");
    return result;
}

class DeviceSelection {
    std::array<std::string, 2> requested;
public:
    DeviceSelection(const char *first, const char *second) {
        if (!first || !second) throw std::invalid_argument("two explicit Z device addresses required");
        requested = {canonical_bdf(first), canonical_bdf(second)};
        if (requested[0] == requested[1]) throw std::invalid_argument("duplicate requested GPU");
    }

    static void check_count(int count) {
        if (count != 2) throw std::invalid_argument("expected exactly two visible GPUs");
    }

    std::array<int, 2> resolve(const std::array<DeviceIdentity, 2> &visible) const {
        std::array<int, 2> ordinals{-1, -1};
        for (int i = 0; i < 2; ++i) {
            const auto &arch = visible[i].architecture;
            if (arch.substr(0, arch.find(':')) != "gfx900")
                throw std::invalid_argument("expected gfx900");
            const auto address = canonical_bdf(visible[i].address);
            const int rank = address == requested[0] ? 0 : 1;
            if (address != requested[rank] || ordinals[rank] != -1)
                throw std::invalid_argument("unexpected or duplicate visible GPU");
            ordinals[rank] = i;
        }
        return ordinals;
    }
};
} // namespace g9image::z::hybrid
