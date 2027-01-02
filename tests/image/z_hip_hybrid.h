#pragma once
#include "z_hip_fixture.h"

namespace g9image::z::hybrid {
inline size_t workspace_bytes(size_t rows) {
    require(rows>=1056 && rows<=1536 && rows%32==0,"Z render row count");
    // 15 parameters plus X, Q/K/V, attended, normalized, projected, two
    // FFN buffers, a rotary table, 64-query scores and global modulation.
    return 723641344 + 4*(rows*(7*3840 + 2*10240 + 128 + 64) + 256 + 4*3840);
}

constexpr size_t layer_bytes=723641344;
constexpr size_t reserve_bytes=size_t(2)<<30;
inline size_t resident_bytes(size_t rows,unsigned device) {
    require(device<2,"invalid Z rank");
    return workspace_bytes(rows)-layer_bytes+(device==0 ? 13 : 17)*layer_bytes;
}
inline void check_capacity(size_t free_bytes,size_t required) {
    require(free_bytes>=reserve_bytes && required<=free_bytes-reserve_bytes,"Z weight headroom");
}

inline unsigned layer_index(const std::string &prefix) {
    for (unsigned i=0; i<30; ++i)
        if (prefix=="layers."+std::to_string(i)) return i;
    throw std::runtime_error("unexpected Z joint layer");
}

inline unsigned rank(const std::string &prefix) {
    return layer_index(prefix)<13 ? 0 : 1;
}

inline Weights parameters(const Weights &weights,const std::string &prefix) {
    Weights result;
    for (const auto &[key,shape] : probe::inventory(3840)) {
        const auto &t=weights.at(prefix+"."+key);
        require(t.dtype=="F32" && t.shape==shape,"hybrid Z checkpoint");
        result.emplace(key,t);
    }
    return result;
}

void identify();
void check_block_headroom();
Matrix joint(const Weights &weights,const std::string &prefix,Matrix x,
             const std::vector<Position> &pos,const Vector &time);
void finish();
} // namespace g9image::z::hybrid
