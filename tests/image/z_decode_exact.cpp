// CPU only. Exercise all decoder stages on synthetic, nonconstant inputs.
#include "vae.h"
#include <cstdio>
#include <random>
#include <unistd.h>
using namespace g9image;

int main() {
    char path[]="/tmp/z-decoder-XXXXXX";
    int fd=mkstemp(path);
    require(fd>=0,"fixture file");
    close(fd);
    struct Cleanup { const char *name; ~Cleanup(){std::remove(name);} } cleanup{path};
    std::ofstream file(path,std::ios::binary);
    Weights weights;
    std::mt19937 rng(17);
    std::uniform_real_distribution<float> sample(-.125f,.125f);
    auto tensor=[&](const std::string &key,Shape shape,float center=0) {
        size_t count=1;
        for (auto axis:shape) count*=axis;
        Floats data(count);
        for (float &x:data) x=center+sample(rng);
        weights.emplace("decoder."+key,Tensor{path,"F32",shape,uint64_t(file.tellp()),count*4,4});
        file.write(reinterpret_cast<char*>(data.data()),count*4);
    };
    auto norm=[&](const std::string &prefix,size_t channels) {
        tensor(prefix+".weight",{channels},1);
        tensor(prefix+".bias",{channels});
    };
    auto conv=[&](const std::string &prefix,size_t in,size_t out,size_t k=3) {
        Shape shape{out,in};
        if (k) shape.insert(shape.end(),{k,k});
        tensor(prefix+".weight",shape);
        tensor(prefix+".bias",{out});
    };
    auto residual=[&](const std::string &prefix,size_t in,size_t out) {
        norm(prefix+".norm1",in);
        conv(prefix+".conv1",in,out);
        norm(prefix+".norm2",out);
        conv(prefix+".conv2",out,out);
        if (in!=out) conv(prefix+".conv_shortcut",in,out,1);
    };
    std::array<size_t,4> dims{16,16,8,4};
    size_t prev=dims[0];
    conv("conv_in",16,prev);
    residual("mid_block.resnets.0",prev,prev);
    norm("mid_block.attentions.0.group_norm",prev);
    for (auto key:{"to_q","to_k","to_v","to_out.0"})
        conv(std::string("mid_block.attentions.0.")+key,prev,prev,0);
    residual("mid_block.resnets.1",prev,prev);
    for (size_t i=0;i<4;++i) {
        auto key="up_blocks."+std::to_string(i);
        for (int j=0;j<3;++j) {
            residual(key+".resnets."+std::to_string(j),prev,dims[i]);
            prev=dims[i];
        }
        if (i<3) conv(key+".upsamplers.0.conv",prev,prev);
    }
    norm("conv_norm_out",prev);
    conv("conv_out",prev,3);
    file.close();
    require(bool(file),"fixture write");
    for (size_t side:{2,7,8}) {
        Floats latent(16*side*side);
        for (auto &x:latent) x=sample(rng);
        setenv("G9_Z_FAST_DECODE","0",1);
        auto reference=ZDecoder(weights,dims,2).decode(latent,side);
        setenv("G9_Z_FAST_DECODE","1",1);
        auto optimized=ZDecoder(weights,dims,2).decode(latent,side);
        require(reference.size()==optimized.size() && !reference.empty() &&
                std::memcmp(reference.data(),optimized.data(),reference.size()*sizeof(float))==0,
                "decoder result changed");
        std::printf("synthetic decoder %zu x %zu byte-identical\n",side,side);
    }
}
