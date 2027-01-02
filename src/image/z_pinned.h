#pragma once
#include "weights.h"

namespace g9image {
// Active Z prompt IDs. Restore the pinned right padding for CPU kernel shapes.
std::vector<Floats> z_pinned(const Weights &weights,const std::vector<uint32_t> &active);
}
