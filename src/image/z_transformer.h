#pragma once
#include "latent.h"
#include "z_block.h"

namespace g9image::z {
// Single square image, no guidance or adapters. Non-omni ZImageTransformer2DModel.
struct Transformer {
    const Weights &w;
    unsigned width=3840, caption_width=2560, layers=30, refiners=2;
    // The CPU reference and supervised hybrid run share the exact same
    // embedding, refiner, output projection and sequence logic.
    using Joint = decltype(&block);
    Joint joint=block;

    static Matrix activate(Matrix rows) {
        for (auto &row:rows) for (auto &x:row) x /= 1.f+std::exp(-x);
        return rows;
    }

    void pad(Matrix &rows, size_t count, const std::string &name) const {
        const auto &param = w.at(name);
        require(param.shape==Shape{1,width} && rows.size()<=count,"Z pad shape");
        for (const auto &row:rows) require(row.size()==width,"Z embedding width");
        rows.resize(count,param.read(0,width));
    }

    Matrix features(const Vector &latent, unsigned side, Matrix caption, float time,
                    unsigned depth, Vector &temb, Matrix *first=nullptr) const {
        require(width && width<=3840 && width%128==0 && layers && layers<=30 &&
                depth<=layers && refiners<=2 && caption_width && caption_width<=2560 &&
                caption.size()<=512, "Z configuration");
        Layout layout(side,caption.size());
        for (const auto &row:caption) require(row.size()==caption_width,"Z caption shape");
        auto packed=patches(Model::ZTurbo,latent,side);
        Matrix x;
        for (auto p=packed.begin();p!=packed.end();p+=64) x.emplace_back(p,p+64);
        auto hidden=activate(linear(w,"t_embedder.mlp.0",{time_features(time)},true));
        temb=linear(w,"t_embedder.mlp.2",hidden,true).at(0);
        require(temb.size()==std::min(width,256u),"Z time shape");
        x=linear(w,"all_x_embedder.2-1",x,true);
        pad(x,layout.image.size(),"x_pad_token");
        caption=linear(w,"cap_embedder.1",rms(w,"cap_embedder.0",std::move(caption)),true);
        pad(caption,layout.caption.size(),"cap_pad_token");
        for (unsigned i=0;i<refiners;++i) {
            x=block(w,"noise_refiner."+std::to_string(i),std::move(x),layout.image,temb);
            caption=block(w,"context_refiner."+std::to_string(i),std::move(caption),layout.caption);
        }
        x.insert(x.end(),caption.begin(),caption.end());
        auto &positions=layout.image;
        positions.insert(positions.end(),layout.caption.begin(),layout.caption.end());
        for (unsigned i=0;i<depth;++i) {
            x=joint(w,"layers."+std::to_string(i),std::move(x),positions,temb);
            if (first && i==0) *first=x;
        }
        return x;
    }

    Vector predict(const Vector &latent, unsigned side, Matrix caption, float time, Matrix *first=nullptr) const {
        Vector temb;
        Matrix x=features(latent,side,std::move(caption),time,layers,temb,first);
        x.resize(side*side/4); // Only image rows reach unpatchify.
        const std::string prefix="all_final_layer.2-1.";
        auto scale=linear(w,prefix+"adaLN_modulation.1",activate({temb}),true).at(0);
        require(scale.size()==width,"Z final modulation");
        for (auto &row:x) {
            double mean=0, var=0;
            for (float f:row) mean+=f;
            mean/=width;
            for (float f:row) var+=(f-mean)*(f-mean);
            double inv=1/std::sqrt(var/width+1e-6);
            for (unsigned d=0;d<width;++d) row[d]=(row[d]-mean)*inv*(1.f+scale[d]);
        }
        Vector result;
        for (const auto &row:linear(w,prefix+"linear",x,true)) {
            require(row.size()==64,"Z output channels");
            for (float f:row) require(std::isfinite(f),"Z nonfinite prediction");
            result.insert(result.end(),row.begin(),row.end());
        }
        return patches(Model::ZTurbo,result,side,true);
    }
};
} // namespace g9image::z
