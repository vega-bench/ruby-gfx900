#include "reference.h"
#include "latent.h"
#include "encoder.h"
#include "resident.h"
#include <iostream>
using namespace g9image;
int main(int argc,char **argv) {
    require(argc==2,"fixture directory");
    const std::string dir=std::string(argv[1])+"/";
    auto w=inspect(dir+"base");
    Encoder tiny{w,2,2,1,2,2};
    auto q=Rows(3,Floats(4,0)),k=Rows(3,Floats(2,0));
    auto att=tiny.attention(q,k,{{1,3},{99,99},{3,7}},{true,false,true});
    require(att[0]==Floats{1,3,1,3} && att[2]==Floats{2,5,2,5},"causal GQA");
    Rows rot{{1,0},{1,0}};
    tiny.rotate(rot);
    require(rot[0][0]==1 && std::abs(rot[1][1]-std::sin(1.f))<1e-6,"rotary");
    require(tiny.project({{1,2}},"test",2)[0]==Floats{5,11},"tiled projection");
    auto layers=inspect(dir+"mini");
    Encoder oracle{layers,2,1,1,2,2};
    auto ztext=oracle.encode(Model::ZTurbo,{0,1},{true,false});
    auto ktext=oracle.encode(Model::Klein4,{0,1},{true,false});
    require(ztext==Rows{{1,2}} && ktext[0]==Floats{1,2,1,2,1,2} && ktext.size()==2,"hidden selection");
    Mapping mapping(dir+"base",4096);
    mapping.warm();
    require(mapping.resident()==mapping.size(),"fixture pages");
    require(*mapping.slice(w.at("test.weight").offset+3,1)==63,"mapped byte");
    bool denied=false;
    try {Mapping small(dir+"base",1);} catch(const std::runtime_error &) {denied=true;}
    require(denied,"memory budget");
    auto pairs=bind_adapter(w,inspect(dir+"adapter"));
    auto &weight=w.at("test.weight");
    auto &pair=pairs.at("test.weight");
    for (float s:{0.f,0.5f,1.f,0.f}) {
        auto y=linear(weight,{1,2},&pair,s);
        require(y==Floats{5+5*s,11-5*s},"projection result");
    }
    for (auto model:{Model::ZTurbo,Model::Klein4}) {
        bool z=model==Model::ZTurbo;
        Floats plane(64*64*(z?16:32));
        for (size_t i=0;i<plane.size();++i) plane[i]=float(i);
        auto packed=patches(model,plane,64);
        require(packed[1]==(z?4096:1) && packed[z?16:2]==(z?1:64),"subpixel order");
        require(patches(model,packed,64,true)==plane,"unpack");
        auto vae=decode_input(model,packed,64,Floats(128,2),Floats(128,0.9999f));
        require(std::abs(vae[1]-(z?1/0.3611f+0.1159f:3.f))<1e-5,"VAE transform");
        auto steps=schedule(model);
        auto trace=schedule(model,512,ScheduleMode::ReferenceTrace);
        require(trace.size()==(z?9:4),"reference calls");
        if (z) {
            Floats unchanged{0.75f};
            euler(unchanged,{42},trace.back());
            require(trace.back().sigma==0 && trace.back().time==1 &&
                    unchanged[0]==0.75f,"terminal reference call");
        }
        Floats x{0};
        for (auto step:steps) {
            euler(x,{1},step);
            std::cout<<Json{{"sigma",step.sigma},{"time",step.time},{"delta",step.multiplier}}<<'\n';
        }
        require(std::abs(x[0]-(model==Model::ZTurbo?1:-1))<1e-6,"terminal step");
    }
    std::ofstream(dir+"rgb.png",std::ios::binary)<<png({-2,1,0,-1,1,0},2,1);
}
