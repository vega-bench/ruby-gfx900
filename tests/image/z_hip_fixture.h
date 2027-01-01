#pragma once
#include "weights.h"
#include "z_attention.h"
#include <array>

namespace g9image::z::probe {
struct Fixture {
    Vector hidden, time, cpu, reference;
    std::vector<Position> pos;
    Weights params;
};

// prepare_z_block.py exports only case zero. Do not accept arbitrary layouts.
inline Weights inputs_header(const std::string &file) {
    std::ifstream in(file, std::ios::binary | std::ios::ate);
    auto bytes = in.tellg();
    require(bytes > 0, "Z input file");
    in.seekg(0);
    return header(in, file, bytes, true);
}

inline std::vector<Position> read_positions(const Tensor &t) {
    require(t.dtype=="I32" && t.shape==Shape{1056,3} && t.bytes==1056*12, "Z positions");
    std::array<unsigned char,1056*12> raw;
    std::ifstream in(t.file, std::ios::binary);
    in.seekg(t.offset);
    require(bool(in.read(reinterpret_cast<char*>(raw.data()),raw.size())), "short positions");
    Layout layout(64,17);
    auto &p = layout.image;
    p.insert(p.end(),layout.caption.begin(),layout.caption.end());
    for (size_t i=0; i<p.size(); ++i) for (size_t j=0; j<3; ++j)
        require(little(raw.data()+12*i+4*j,4)==p[i][j], "wrong case 0 position");
    return p;
}

inline Vector fp32(const Tensor &t, const Shape &shape) {
    require(t.dtype=="F32" && t.shape==shape, "wrong Z fixture tensor");
    return t.read(0,t.bytes/4);
}

inline std::map<std::string, Shape> inventory(unsigned d) {
    require(d==128 || d==256 || d==3840, "unsupported block test dimension");
    unsigned f=d*8/3;
    std::map<std::string, Shape> expected;
    for (auto name : {"attention_norm1","attention_norm2","ffn_norm1","ffn_norm2"})
        expected[std::string(name)+".weight"] = {d};
    for (auto name : {"to_q","to_k","to_v","to_out.0"})
        expected[std::string("attention.")+name+".weight"] = {d,d};
    for (auto name : {"norm_q","norm_k"})
        expected[std::string("attention.")+name+".weight"] = {128};
    expected["feed_forward.w1.weight"]={f,d};
    expected["feed_forward.w2.weight"]={d,f};
    expected["feed_forward.w3.weight"]={f,d};
    expected["adaLN_modulation.0.weight"]={4*d,std::min(d,256u)};
    expected["adaLN_modulation.0.bias"]={4*d};
    return expected;
}

inline Fixture load(const std::string &dir, const std::string &reference,
                    const std::array<std::string,3> &shards) {
    Fixture f;
    auto input = inputs_header(dir+"/inputs.safetensors");
    auto cpu = inspect(dir+"/expected.safetensors");
    auto ref = inspect(reference+"/first-block.safetensors");
    require(input.size()==3 && cpu.size()==1 && ref.size()==1,"Z fixture inventory");
    f.pos=read_positions(input.at("positions"));
    f.hidden=fp32(input.at("hidden"),{1056,3840});
    f.time=fp32(input.at("time_embedding"),{256});
    f.cpu=fp32(cpu.at("value"),{1056,3840});
    f.reference=fp32(ref.at("value"),{1,1056,3840});
    Weights all;
    for (const auto &path : shards) merge(all,inspect(path));
    require(all.size()==521,"unexpected Z transformer inventory");
    uint64_t total=0, bytes=0;
    for (const auto &[name,t] : all) {
        require(t.dtype=="F32","non-F32 Z checkpoint");
        total+=t.bytes;
        if (name.compare(0,9,"layers.0.")==0) {
            f.params.emplace(name.substr(9),t);
            bytes+=t.bytes;
        }
    }
    require(total==24619634944ULL && bytes==723641344 && f.params.size()==15,"Z block inventory");
    for (const auto &[name,shape] : inventory(3840))
        require(f.params.at(name).shape==shape,"Z block shape: "+name);
    return f;
}

struct Error { double relative_l2, relative_peak; };
inline Error compare(const Vector &out, const Vector &expected) {
    require(!out.empty() && out.size()==expected.size(),"Z result length");
    double diff=0, norm=0, peak=0, error=0;
    for (size_t i=0; i<out.size(); ++i) {
        if (!std::isfinite(out[i]) || !std::isfinite(expected[i]))
            throw std::runtime_error("nonfinite Z comparison");
        double x=expected[i], delta=double(out[i])-x;
        diff+=delta*delta;
        norm+=x*x;
        peak=std::max(peak,std::abs(x));
        error=std::max(error,std::abs(delta));
    }
    require(norm>0 && peak>0,"empty Z reference");
    return {std::sqrt(diff/norm),error/peak};
}
inline bool passes(Error e) { return e.relative_l2<=1e-4 && e.relative_peak<=1e-3; }
// Returns errors vs CPU and Diffusers respectively. Require passes() for both.
std::array<Error,2> compare_first(const std::string &dir,const std::string &reference,
                                  const std::array<std::string,3> &shards,size_t &bytes);
} // namespace g9image::z::probe
