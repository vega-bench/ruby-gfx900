#pragma once
#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace g9 {
constexpr size_t NEMO_STAGE_RESERVE = size_t{2} << 30;

// The temporary layer is unnecessary only when every expert is resident,
// including the MTP block. Equality permits an entirely cold pool.
inline size_t nemo_stage_budget(size_t free, size_t wanted, size_t total, size_t scratch, bool cold_mtp) {
    if (free >= NEMO_STAGE_RESERVE) {
        const size_t room = free - NEMO_STAGE_RESERVE;
        if (!cold_mtp && wanted >= total && room >= total) return total;
        if (room >= scratch) return std::min(wanted, room - scratch);
    }
    throw std::runtime_error("Nemo: no headroom for staging");
}
} // namespace g9
