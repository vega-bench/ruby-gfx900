// CPU-only layer trace. Optionally run the HIP graph using its host BLAS backend.
#include "z_transformer.h"
#include "z_hip_hybrid.h"
#define G9_Z_HOST_TEST
#include "z_hip_block.hip"
#include <iostream>

using namespace g9image;
using namespace g9image::z;

static bool simulate;
static void emit(const Vector &r) {
    std::cout.write(reinterpret_cast<const char *>(r.data()),r.size()*sizeof(float));
    require(bool(std::cout),"trace write");
}

static Matrix trace(const Weights &w,const std::string &prefix,Matrix x,
                    const std::vector<Position> &pos,const Vector &time) {
    if (prefix=="layers.0") for (const auto &r:x) emit(r);
    if (simulate) {
        probe::Fixture f;
        f.params=hybrid::parameters(w,prefix);
        f.pos=pos;
        f.time=time;
        for (const auto &r:x) f.hidden.insert(f.hidden.end(),r.begin(),r.end());
        size_t bytes=0;
        auto out=probe::evaluate(f,3840,bytes);
        require(out.size()==x.size()*3840,"simulation shape");
        for (size_t i=0;i<x.size();++i) std::copy_n(out.begin()+i*3840,3840,x[i].begin());
    } else x=block(w,prefix,std::move(x),pos,time);
    for (const auto &r:x) emit(r);
    std::cerr<<prefix<<'\n';
    return x;
}

int main(int argc,char **argv) try {
    require(argc==6,"expected cpu/host, frozen fixture and three shards");
    simulate=std::string(argv[1])=="host";
    require(simulate || std::string(argv[1])=="cpu","invalid mode");
    auto data=inspect(argv[2]);
    Weights w;
    for (int i=3;i<argc;++i) merge(w,inspect(argv[i]));
    Transformer net{w};
    net.joint=trace;
    Matrix caption;
    for (size_t i=0;i<17;++i) caption.push_back(data.at("caption").read(i*2560,2560));
    emit(net.predict(data.at("latent").read(0,65536),64,caption,data.at("time").read(0,1)[0]));
    return 0;
} catch (const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
