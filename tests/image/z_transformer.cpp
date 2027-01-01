#include "z_transformer.h"
#include <iostream>
using namespace g9image;

int main(int argc, char **argv) try {
    require(argc>=3,"expected tiny, block-input, first or predict and input fixture");
    std::string mode=argv[1];
    bool tiny=mode=="tiny";
    require(tiny ? argc==3 : (mode=="first" || mode=="predict" || mode=="block-input") && argc==6,"Z transformer arguments");
    auto fixture=inspect(argv[2]);
    Weights w;
    if (tiny) w=fixture;
    else for (int i=3;i<argc;++i) merge(w,inspect(argv[i]));
    z::Transformer net{w};
    unsigned side=64;
    if (tiny) {
        net.width=128;
        net.caption_width=16;
        net.layers=2;
        net.refiners=1;
        side=8;
    }
    const auto &input=fixture.at("latent"), &context=fixture.at("caption"), &time=fixture.at("time");
    require(input.shape==Shape{16,side,side} && context.shape.size()==2 &&
            context.shape[0]<=512 && context.shape[1]==net.caption_width && time.shape==Shape{1},"fixture shape");
    auto latent=input.read(0,16*side*side);
    z::Matrix caption;
    for (size_t i=0;i<context.shape[0];++i)
        caption.push_back(context.read(i*net.caption_width,net.caption_width));
    float t=time.read(0,1)[0];
    auto emit=[](const Floats &v) {
        std::cout.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(float));
        require(bool(std::cout),"write failed");
    };
    if (mode=="block-input") {
        Floats temb;
        auto rows=net.features(latent,side,caption,t,0,temb);
        emit(temb);
        for (const auto &row:rows) emit(row);
        return 0;
    }
    if (mode!="predict") {
        Floats temb;
        for (const auto &row:net.features(latent,side,caption,t,1,temb)) emit(row);
    }
    if (mode!="first") emit(net.predict(latent,side,caption,t));
    return 0;
} catch (const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
