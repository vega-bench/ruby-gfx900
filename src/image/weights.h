#pragma once
#include <nlohmann/json.hpp>
#include <algorithm>
#include <limits>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <optional>
#include <vector>

namespace g9image {
enum class Model { ZTurbo, Klein4 };
using Floats = std::vector<float>;
using Json = nlohmann::json;
using Shape = std::vector<uint64_t>;
inline void require(bool ok, const std::string &why) {
    if (!ok) throw std::runtime_error(why);
}
inline uint64_t number(const Json &v) {
    require(v.is_number_unsigned(), "expected unsigned integer");
    return v.get<uint64_t>();
}
inline uint64_t little(const unsigned char *p, unsigned n) {
    uint64_t v = 0;
    while (n) v = (v << 8) | p[--n];
    return v;
}
struct Tensor {
    std::string file, dtype;
    Shape shape;
    uint64_t offset, bytes;
    unsigned width;

    // Read bounded slices, so a caller need not expand whole shards to FP32.
    std::vector<float> read(uint64_t first, uint64_t count) const {
        require(dtype!="I64" && dtype!="I32","integer is not a floating tensor");
        require(count <= (1u << 22) && first <= bytes / width &&
                count <= bytes / width - first, "invalid tensor slice");
        std::ifstream in(file, std::ios::binary);
        in.seekg(offset + first * width);
#if defined(G9_IMAGE_DIRECT_F32) && defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        // The payload already has native binary32 layout on this host.
        if (dtype == "F32" && width == 4 && sizeof(float) == 4 &&
            std::numeric_limits<float>::is_iec559) {
            std::vector<float> out(count);
            require(bool(in.read(reinterpret_cast<char *>(out.data()), count * 4)), "short weight read");
            if (!std::all_of(out.begin(), out.end(), [](float x){ return std::isfinite(x); }))
                throw std::runtime_error("nonfinite weight");
            return out;
        }
#endif
        // Expand BF16 by placing its two bytes in the high half of binary32.
        // Select the layout once per panel rather than once per coefficient.
        if (dtype == "BF16" && width == 2) {
            std::vector<unsigned char> raw(count*2);
            require(bool(in.read(reinterpret_cast<char*>(raw.data()),raw.size())), "short weight read");
            std::vector<float> out(count);
            for (size_t i=0;i<count;++i) {
                uint32_t bits=(uint32_t(raw[2*i+1])<<24) | (uint32_t(raw[2*i])<<16);
                std::memcpy(&out[i],&bits,4);
            }
            if (!std::all_of(out.begin(),out.end(),[](float x){return std::isfinite(x);}))
                throw std::runtime_error("nonfinite weight");
            return out;
        }
        std::vector<unsigned char> raw(count * width);
        require(bool(in.read(reinterpret_cast<char *>(raw.data()), raw.size())), "short weight read");
        std::vector<float> out(count);
        for (size_t i = 0; i < count; ++i) {
            uint32_t bits = little(raw.data() + i * width, width);
            if (dtype == "F16") {
                int e = (bits >> 10) & 31;
                require(e != 31, "nonfinite F16");
                out[i] = std::ldexp(float((bits & 1023) + (e ? 1024 : 0)), e ? e - 25 : -24);
                if (bits & 32768) out[i] = -out[i];
            } else {
                std::memcpy(&out[i], &bits, 4);
                require(std::isfinite(out[i]), "nonfinite weight");
            }
        }
        return out;
    }
};
using Weights = std::map<std::string, Tensor>;
inline Weights header(std::istream &in, const std::string &file, uint64_t size,
                      bool allow_z_positions = false) {
    unsigned char prefix[8];
    require(size >= 10 && size <= INT64_MAX && bool(in.read((char *)prefix, 8)), "bad file size");
    uint64_t n = little(prefix, 8);
    require(n >= 2 && n <= (32u << 20) && n <= size - 8, "invalid header size");
    std::string text(n, ' ');
    require(bool(in.read(text.data(), n)) && text.front() == '{', "invalid header");
    std::vector<std::set<std::string>> keys;
    auto j = Json::parse(text, [&](int depth, Json::parse_event_t event, Json &v) {
        require(depth < 12, "header nesting");
        using E = Json::parse_event_t;
        if (event == E::object_start) keys.emplace_back();
        if (event == E::key) require(keys.back().insert(v.get<std::string>()).second, "duplicate key");
        if (event == E::object_end) keys.pop_back();
        return true;
    });
    Weights w;
    std::vector<std::pair<uint64_t,uint64_t>> ranges;
    for (const auto &[name, v] : j.items()) {
        if (name == "__metadata__") continue;
        std::string type = v.at("dtype");
        bool counter = type=="I64" && name=="bn.num_batches_tracked" &&
                       v.at("shape").is_array() && v.at("shape").empty();
        bool positions = allow_z_positions && type == "I32" && name == "positions" &&
                         v.at("shape") == Json::array({1056, 3});
        require(counter || positions || type == "F32" || type == "BF16" || type == "F16",
                "unsupported dtype " + type);
        unsigned width = counter ? 8 : (type == "F32" || positions) ? 4 : 2;
        const auto &o = v.at("data_offsets"), &s = v.at("shape");
        require(!name.empty() && o.is_array() && o.size() == 2 && s.is_array() && s.size() <= 8, "invalid tensor");
        uint64_t a = number(o.at(0)), b = number(o.at(1)), bytes = width;
        require(a < b && b <= size - n - 8, "bad offset");
        Shape dims;
        for (auto &d : s) {
            auto dim = number(d);
            require(dim && dim <= (b-a)/bytes, "invalid shape");
            bytes *= dim;
            dims.push_back(dim);
        }
        require(bytes == b-a, "shape mismatch");
        ranges.emplace_back(a,b);
        w.emplace(name, Tensor{file,type,dims,n+8+a,bytes,width});
    }
    std::sort(ranges.begin(), ranges.end());
    uint64_t end = 0;
    for (auto [a,b] : ranges) {
        require(a == end, "hole or overlap");
        end = b;
    }
    require(!w.empty() && end == size-n-8, "unused payload");
    return w;
}
inline Weights inspect(const std::string &path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    auto size = f.tellg();
    require(size > 0, "cannot read " + path);
    f.seekg(0);
    return header(f, path, size);
}
inline void merge(Weights &dst, Weights src) {
    dst.merge(src);
    require(src.empty(), "duplicate tensor across shards");
}
struct Pair { Tensor a, b; std::optional<Tensor> alpha; };
inline std::map<std::string, Pair> bind_adapter(const Weights &base, const Weights &adapter) {
    std::map<std::string, Pair> pairs;
    std::map<std::string,std::string> lookup;
    for (const auto &[name,t]:base) {
        if (t.shape.size()!=2 || name.size()<8 || name.substr(name.size()-7)!=".weight") continue;
        std::string key="lora_unet_"+name.substr(0,name.size()-7);
        std::replace(key.begin(),key.end(),'.','_');
        if (!lookup.emplace(key,name).second) lookup[key].clear();
    }
    size_t used=0;
    for (const auto &[name,a] : adapter) {
        bool flat=name.rfind("lora_unet_",0)==0;
        std::string suffix=flat ? ".lora_down.weight" : ".lora_A.weight";
        if (name.size()<=suffix.size() || name.substr(name.size()-suffix.size())!=suffix) continue;
        auto stem=name.substr(0,name.size()-suffix.size());
        const auto &b=adapter.at(stem+(flat ? ".lora_up.weight" : ".lora_B.weight"));
        std::optional<Tensor> alpha;
        if (flat) {
            alpha=adapter.at(stem+".alpha");
            require(alpha->bytes==alpha->width,"expected scalar alpha");
            ++used;
        }
        used+=2;
        for (std::string prefix : {"diffusion_model.", "transformer."}) {
            if (stem.rfind(prefix,0)==0) { stem.erase(0,prefix.size()); break; }
        }
        auto target=flat ? lookup.at(stem) : stem+".weight";
        // Klein dual-stream attention wraps its output projection in a list.
        // Single-stream blocks have a direct projection with the original key.
        if (!base.count(target) && stem.rfind("transformer_blocks.",0)==0 &&
            stem.size()>=12 && stem.substr(stem.size()-12)==".attn.to_out")
            target=stem+".0.weight";
        require(base.count(target), "missing target " + target);
        const auto &s = base.at(target).shape;
        require(a.shape.size()==2 && b.shape.size()==2 && a.shape[0]==b.shape[1] &&
                s == Shape{b.shape[0],a.shape[1]}, "adapter mismatch " + target);
        require(pairs.emplace(target, Pair{a,b,alpha}).second, "duplicate adapter target");
    }
    require(!pairs.empty() && used == adapter.size(), "unpaired or unsupported adapter tensor");
    return pairs;
}
} // namespace g9image
