// Offline diagnostic. Compare a continuous pass and isolated layers to the
// 37 saved hidden states of the pinned Qwen3 encoder. No decoder or GPU.
#include "encoder_output.h"
#include "resident.h"
#include <iostream>
using namespace g9image;

static Rows state(const Tensor &t,size_t layer,size_t count) {
    const size_t stride=count*2560;
    auto values=t.read(layer*stride,stride);
    Rows rows;
    for (size_t i=0;i<stride;i+=2560)
        rows.emplace_back(values.begin()+i,values.begin()+i+2560);
    return rows;
}

static Json diff(const Rows &actual,const Rows &expected) {
    double error=0,norm=0,maximum=0;
    size_t changed=0;
    require(actual.size()==expected.size(),"row count");
    for (size_t r=0;r<expected.size();++r) {
        require(actual[r].size()==expected[r].size(),"width");
        for (size_t i=0;i<expected[r].size();++i) {
            double ref=expected[r][i], delta=actual[r][i]-ref;
            error+=delta*delta;
            norm+=ref*ref;
            maximum=std::max(maximum,std::abs(delta));
            changed+=delta!=0;
        }
    }
    require(norm>0 && std::isfinite(error),"invalid reference or output");
    return Json{{"relative_l2",std::sqrt(error/norm)},{"max_abs",maximum},{"changed",changed}};
}

int main(int argc,char **argv) try {
    const bool first=argc==4 && std::string(argv[3])=="--first-norm";
    require(argc==3 || first,"expected model root and reference capture");
    std::string dir=std::string(argv[2])+"/";
    auto t=inspect(dir+"states.safetensors").at("value");
    require(t.dtype=="F32" && t.shape.size()==3 && t.shape[0]==37 &&
            t.shape[1]>0 && t.shape[1]<=512 && t.shape[2]==2560,"hidden-state shape");
    size_t count=t.shape[1];
    auto conditioning=inspect(dir+"conditioning.safetensors").at("value");
    require(conditioning.dtype=="F32" && conditioning.shape==Shape{count,2560} &&
            state(conditioning,0,count)==state(t,35,count),"invalid penultimate state");
    Json tokens;
    std::ifstream(dir+"tokens.json")>>tokens;
    auto &ids=tokens.at("input_ids"), &mask=tokens.at("attention_mask");
    require(ids.is_array() && ids.size()==512 && mask.is_array() && mask.size()==512,"token layout");
    auto w=indexed(std::string(argv[1])+"/text_encoder/model.safetensors.index.json");
    Encoder enc{w};
    auto &emb=w.at("model.embed_tokens.weight");
    require(emb.shape==Shape{151936,2560},"embedding table");
    Rows x;
    for (size_t i=0;i<ids.size();++i) {
        require(mask[i]==(i<count) || mask[i]==unsigned(i<count),"unexpected padding");
        auto id=number(ids[i]);
        require(id<emb.shape[0],"invalid id");
        if (i<count) x.push_back(emb.read(id*2560,2560));
    }
    auto prior=state(t,0,count);
    require(x==prior,"embedding mismatch");
    if (first) {
        write_conditioning(std::cout,enc.norm(x,"model.layers.0.input_layernorm",2560),Model::ZTurbo);
        return 0;
    }
    std::vector<bool> active(count,true);
    for (size_t i=0;i<35;++i) {
        auto next=state(t,i+1,count);
        enc.block(x,active,i);
        enc.block(prior,active,i);
        std::cout<<Json{{"layer",i},{"continuous",diff(x,next)},{"isolated",diff(prior,next)}}.dump()
                 <<std::endl;
        prior=std::move(next);
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr<<"Z encoder diagnostic failed: "<<e.what()<<"\n";
    return 1;
}
