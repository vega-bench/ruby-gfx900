#pragma once
#include <cstdint>
#include <vector>

namespace g9image {
// One 512x512 request. Contiguous planar FP32 with shape [16,1,64,64].
std::vector<float> z_initial_noise(uint32_t seed);
} // namespace g9image
