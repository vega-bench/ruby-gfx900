#pragma once
#include "weights.h"

namespace g9image {
// A single planar latent <-> row-major 2x2 image tokens. Z keeps channels
// innermost. Klein packs the four subpixels within each channel.
inline Floats patches(Model model,const Floats &src,size_t side,bool inverse=false) {
    size_t channels=model==Model::ZTurbo ? 16 : 32;
    require(side && side<=128 && side%2==0 && src.size()==channels*side*side,"latent size");
    Floats dst(src.size());
    for (size_t y=0;y<side;++y) for(size_t x=0;x<side;++x) {
        size_t token=(y/2)*(side/2)+x/2, sub=2*(y%2)+x%2;
        for (size_t c=0;c<channels;++c) {
            size_t flat=(c*side+y)*side+x;
            size_t packed=token*4*channels+(model==Model::ZTurbo ? sub*channels+c : c*4+sub);
            if (inverse) dst[flat]=src[packed];
            else dst[packed]=src[flat];
        }
    }
    return dst;
}
inline Floats decode_input(Model model,Floats tokens,size_t side,
                           const Floats &mean={},const Floats &variance={}) {
    if (model==Model::Klein4) {
        require(mean.size()==128 && variance.size()==128,"missing VAE statistics");
        for (size_t i=0;i<tokens.size();++i) {
            size_t k=i%128;
            require(variance[k]>=0,"negative variance");
            tokens[i]=tokens[i]*std::sqrt(variance[k]+0.0001f)+mean[k];
        }
    } else {
        for (auto &v:tokens) v=v/0.3611f+0.1159f;
    }
    for (auto v:tokens) require(std::isfinite(v),"invalid VAE input");
    return patches(model,tokens,side,true);
}
} // namespace g9image
