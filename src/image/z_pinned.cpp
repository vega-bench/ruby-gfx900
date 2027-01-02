// Pinned FP32 CPU path. Stream one projection at a time and stop before
// the last Qwen block. Only this translation unit depends on ATen.
#include "z_pinned.h"
#include <ATen/ATen.h>
#include <c10/core/InferenceMode.h>

namespace g9image {
std::vector<Floats> z_pinned(const Weights &weights,const std::vector<uint32_t> &active) {
    c10::InferenceMode inference;
    constexpr int64_t n=512, d=2560, head=128;
    constexpr uint32_t pad=151643;
    require(!active.empty() && active.size()<=n,"invalid Z token count");
    const auto &emb=weights.at("model.embed_tokens.weight");
    require(emb.shape==Shape{151936,d},"Z embedding shape");
    auto x=at::empty({1,n,d},at::kFloat);
    for (size_t i=0;i<n;++i) {
        auto id=i<active.size()?active[i]:pad;
        require(id<emb.shape[0],"Z token range");
        auto row=emb.read(id*d,d);
        std::copy(row.begin(),row.end(),x.data_ptr<float>()+i*d);
    }
    auto position=at::arange(n,at::kFloat);
    auto mask=at::ones({1,1,n,n},at::kBool).tril() & (position<int64_t(active.size()));
    auto inv=1.f/at::pow(1000000.,at::arange(0,head,2,at::kFloat)/head);
    auto freq=at::matmul(inv.view({1,head/2,1}),position.view({1,1,n})).transpose(1,2);
    auto phase=at::cat({freq,freq},-1).unsqueeze(1);
    auto c=phase.cos(),s=phase.sin();
    for (int i=0;i<35;++i) {
        auto p="model.layers."+std::to_string(i)+".";
        auto project=[&](const at::Tensor &input,const std::string &key,uint64_t rows) {
            const auto &w=weights.at(p+key+".weight");
            uint64_t cols=input.size(-1),count=rows*cols;
            require(w.shape==Shape{rows,cols},"Z projection shape");
            auto weight=at::empty({int64_t(rows),int64_t(cols)},at::kFloat);
            for (uint64_t start=0;start<count;start+=1u<<22) {
                auto tile=w.read(start,std::min<uint64_t>(count-start,1u<<22));
                std::copy(tile.begin(),tile.end(),weight.data_ptr<float>()+start);
            }
            return at::linear(input,weight);
        };
        auto norm=[&](const at::Tensor &input,const std::string &key) {
            uint64_t width=input.size(-1);
            const auto &w=weights.at(p+key+".weight");
            require(w.shape==Shape{width},"Z normalization shape");
            auto gain=w.read(0,width);
            auto factor=at::rsqrt(input.square().mean(-1,true)+1e-6f);
            return at::from_blob(gain.data(),{int64_t(width)},at::kFloat)*(input*factor);
        };
        auto a=norm(x,"input_layernorm");
        auto rotate=[&](std::string axis,int64_t heads) {
            auto y=project(a,"self_attn."+axis+"_proj",heads*head).view({1,n,heads,head});
            y=norm(y,"self_attn."+axis+"_norm").transpose(1,2);
            auto half=y.chunk(2,-1);
            return y*c+at::cat({-half[1],half[0]},-1)*s;
        };
        auto q=rotate("q",32);
        auto k=rotate("k",8).repeat_interleave(4,1);
        auto v=project(a,"self_attn.v_proj",8*head).view({1,n,8,head}).transpose(1,2).repeat_interleave(4,1);
        auto att=at::scaled_dot_product_attention(q,k,v,mask,0.,false,1./std::sqrt(double(head)));
        x=x+project(att.transpose(1,2).contiguous().view({1,n,32*head}),"self_attn.o_proj",d);
        a=norm(x,"post_attention_layernorm");
        auto gate=at::silu(project(a,"mlp.gate_proj",9728));
        x=x+project(gate*project(a,"mlp.up_proj",9728),"mlp.down_proj",d);
    }
    require(x.is_contiguous() && x.isfinite().all().item<bool>(),"invalid Z conditioning");
    std::vector<Floats> result;
    for (size_t i=0;i<active.size();++i) {
        auto row=x.data_ptr<float>()+i*d;
        result.emplace_back(row,row+d);
    }
    return result;
}
}
