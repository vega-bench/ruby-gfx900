#pragma once
#include "encoder.h"
#include <ostream>

namespace g9image {
// Single-tensor safetensors output shared by both standalone encoders.
inline void write_conditioning(std::ostream &out, const Rows &rows, Model family) {
    size_t cols=rows.at(0).size();
    require(cols>0,"empty conditioning");
    for (const auto &row:rows) require(row.size()==cols,"ragged conditioning");
    Json shape=Json::array({rows.size(),cols});
    if (family==Model::Klein4) shape=Json::array({1,rows.size(),cols});
    Json desc={{"dtype","F32"},{"shape",shape},{"data_offsets",{0,rows.size()*cols*4}}};
    std::string meta=Json{{"value",desc}}.dump();
    while (meta.size()%8) meta.push_back(' ');
    uint64_t bytes=meta.size();
    uint16_t endian=1;
    require(*reinterpret_cast<unsigned char *>(&endian)==1,"little endian output required");
    out.write(reinterpret_cast<const char *>(&bytes),8);
    out<<meta;
    for (auto &row:rows) out.write(reinterpret_cast<const char *>(row.data()),cols*4);
    require(bool(out.flush()),"output error");
}
} // namespace g9image
