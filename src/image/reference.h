#pragma once
#include "weights.h"
#include <zlib.h>

namespace g9image {
struct Step { float sigma, time, multiplier; };

// Batch-one text-to-image schedules. Do not use for edit conditioning.
enum class ScheduleMode { EffectiveUpdates, ReferenceTrace };
inline std::vector<Step> schedule(Model model, int pixels = 512,
                                  ScheduleMode mode = ScheduleMode::EffectiveUpdates) {
    require(pixels == 512 || pixels == 1024, "unsupported resolution");
    const bool z = model == Model::ZTurbo;
    const int steps = z ? 8 : 4;
    const int seq = (pixels / 16) * (pixels / 16);
    const double low = 1.89833333 + 8.73809524e-5 * seq;
    const double high = 0.45666666 + 0.00016927 * seq;
    const double shift = z ? 3.0 : std::exp(low + (steps-10)*(high-low)/190);
    auto sigma = [&](int i) {
        double t = double(steps-i)/steps;
        return float(t*shift/(1+(shift-1)*t));
    };
    std::vector<Step> result;
    for (int i=0; i<steps; ++i) {
        float s = sigma(i);
        result.push_back({s, z ? (1000.f-1000.f*s)/1000.f : s, (z ? -1 : 1)*(sigma(i+1)-s)});
    }
    // Diffusers 0.37.0 runs a final Z forward at sigma zero for the full trace.
    if (z && mode == ScheduleMode::ReferenceTrace) result.push_back({0, 1, 0});
    return result;
}
inline void euler(Floats &x, const Floats &prediction, Step step) {
    require(x.size()==prediction.size(), "latent shape");
    for (size_t i=0;i<x.size();++i) {
        x[i] += prediction[i]*step.multiplier;
        require(std::isfinite(x[i]),"invalid latent");
    }
}

// CPU oracle for a single linear projection. Keep base and adapter immutable.
// Use explicit alpha/rank when available. Otherwise caller supplies effective scale.
inline Floats linear(const Tensor &w, const Floats &x, const Pair *pair=nullptr, float scale=0) {
    require(w.shape.size()==2 && w.shape[1]==x.size() && !x.empty(), "linear dimensions");
    require(std::isfinite(scale) && (!scale || pair), "bad scale");
    Floats y(w.shape[0]);
    for (size_t i=0;i<y.size();++i) {
        auto row = w.read(i*x.size(),x.size());
        for (size_t j=0;j<x.size();++j) y[i] += row[j]*x[j];
    }
    if (scale) {
        if (pair->alpha) scale*=pair->alpha->read(0,1)[0]/pair->a.shape[0];
        require(std::isfinite(scale),"nonfinite adapter strength");
        auto delta = linear(pair->b,linear(pair->a,x));
        require(delta.size()==y.size(),"delta shape");
        for (size_t i=0;i<y.size();++i) y[i] += scale*delta[i];
    }
    return y;
}

// Planar VAE output [-1,1] to an RGB8 PNG in memory. No client file paths.
inline std::string png(const Floats &rgb, unsigned w, unsigned h) {
    require(w && h && w<=1024 && h<=1024 && rgb.size()==3*w*h,"bad image size");
    std::vector<Bytef> raw(h*(1+3*w));
    for (unsigned i=0;i<w*h;++i) for (unsigned c=0;c<3;++c) {
        float v=rgb[c*w*h+i];
        require(std::isfinite(v),"invalid pixel");
        raw[1+i/w+3*i+c]=Bytef(std::lround((std::clamp(v,-1.f,1.f)+1)*127.5f));
    }
    uLongf n=compressBound(raw.size());
    std::string data(n,0);
    require(compress2((Bytef *)data.data(),&n,raw.data(),raw.size(),3)==Z_OK,"PNG compression");
    data.resize(n);
    std::string result="\x89PNG\r\n\x1a\n";
    auto be=[](uint32_t v) {
        std::string b(4,0);
        for (int i=3;i>=0;--i) { b[i]=char(v&255); v>>=8; }
        return b;
    };
    auto chunk=[&](std::string type, const std::string &body) {
        auto both=type+body;
        result+=be(body.size())+both+be(crc32(0,(const Bytef *)both.data(),both.size()));
    };
    chunk("IHDR",be(w)+be(h)+std::string("\x08\x02\0\0\0",5));
    chunk("IDAT",data);
    chunk("IEND","");
    return result;
}
} // namespace g9image
