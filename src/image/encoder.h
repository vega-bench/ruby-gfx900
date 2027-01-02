#pragma once
#include "weights.h"
#ifdef G9_Z_ENCODER_BLAS
#include "z_block.h"
#endif

namespace g9image {
// Slow batch-one correctness oracle. Token IDs and masks come from the
// checkpoint's chat template. No pooling, LM head or final RMS normalization.
using Rows = std::vector<Floats>;
struct Encoder {
    const Weights &weights;
    size_t hidden=2560, heads=32, kv=8, dim=128, intermediate=9728;
    float theta=1000000.f;

    Rows project(const Rows &x,const std::string &key,size_t width) const {
        auto &w=weights.at(key+".weight");
        size_t cols=x.at(0).size();
        require(cols && cols<=4194304 && w.shape==Shape{width,cols},"projection "+key);
#ifdef G9_Z_ENCODER_BLAS
        return z::linear(weights,key,x);
#else
        Rows y(x.size(),Floats(width));
        for (size_t i=0;i<width;) {
            size_t count=std::min(width-i,4194304/cols);
            auto tile=w.read(i*cols,count*cols);
            for (size_t t=0;t<x.size();++t) {
                require(x[t].size()==cols,"ragged input");
                for (size_t r=0;r<count;++r) {
                    float sum=0;
                    for (size_t k=0;k<cols;++k) sum+=x[t][k]*tile[r*cols+k];
                    y[t][i+r]=sum;
                }
            }
            i+=count;
        }
        return y;
#endif
    }
    Rows norm(Rows x,const std::string &key,size_t width) const {
        auto &w=weights.at(key+".weight");
        require(w.shape==Shape{width} && width,"RMS gain");
        auto gain=w.read(0,width);
        for (auto &row:x) {
            require(row.size()%width==0,"RMS shape");
            for (size_t j=0;j<row.size();j+=width) {
#ifdef G9_Z_ENCODER_RMS
                double squares=0;
                for (size_t d=0;d<width;++d) squares+=double(row[j+d])*row[j+d];
                float scale=1.f/std::sqrt(float(squares/width)+1e-6f);
                for (size_t d=0;d<width;++d) row[j+d]=(row[j+d]*scale)*gain[d];
#else
                float sum=0;
                for (size_t d=0;d<width;++d) sum+=row[j+d]*row[j+d];
                float inv=1/std::sqrt(sum/width+1e-6f);
                for (size_t d=0;d<width;++d) row[j+d]*=gain[d]*inv;
#endif
            }
        }
        return x;
    }
    void rotate(Rows &x) const {
        for (size_t t=0;t<x.size();++t) {
            require(dim && dim%2==0 && x[t].size()%dim==0,"RoPE shape");
            for (size_t h=0;h<x[t].size();h+=dim) for (size_t d=0;d<dim/2;++d) {
                double angle=t*std::pow(double(theta),-2.0*d/dim);
                float c=std::cos(angle),s=std::sin(angle);
                float a=x[t][h+d],b=x[t][h+d+dim/2];
                x[t][h+d]=a*c-b*s;
                x[t][h+d+dim/2]=a*s+b*c;
            }
        }
    }
    Rows attention(const Rows &q,const Rows &k,const Rows &v,const std::vector<bool> &mask) const {
        require(kv && heads && dim && heads%kv==0 && mask.size()==q.size() &&
                q.size()==k.size() && k.size()==v.size(),"attention shape");
        Rows y(q.size(),Floats(heads*dim));
        for (size_t t=0;t<q.size();++t) {
            require(q[t].size()==heads*dim && k[t].size()==kv*dim && v[t].size()==kv*dim,"head shape");
            for (size_t h=0;h<heads;++h) {
                size_t start=(h/(heads/kv))*dim;
                Floats scores(t+1);
                float peak=-INFINITY;
                for (size_t i=0;i<=t;++i) if (mask[i]) {
                    for (size_t d=0;d<dim;++d) scores[i]+=q[t][h*dim+d]*k[i][start+d];
                    scores[i]/=std::sqrt(float(dim));
                    peak=std::max(peak,scores[i]);
                }
                if (peak==-INFINITY) continue;
                float den=0;
                for (size_t i=0;i<=t;++i) if (mask[i]) {
                    float a=std::exp(scores[i]-peak);
                    den+=a;
                    for (size_t d=0;d<dim;++d) y[t][h*dim+d]+=a*v[i][start+d];
                }
                require(den>0 && std::isfinite(den),"attention overflow");
                for (size_t d=0;d<dim;++d) y[t][h*dim+d]/=den;
            }
        }
        return y;
    }
    static void residual(Rows &x,const Rows &delta) {
        require(x.size()==delta.size(),"sequence mismatch");
        for (size_t t=0;t<x.size();++t) {
            require(x[t].size()==delta[t].size(),"residual mismatch");
            for (size_t d=0;d<x[t].size();++d) {
                x[t][d]+=delta[t][d];
                require(std::isfinite(x[t][d]),"encoder overflow");
            }
        }
    }
    void block(Rows &x,const std::vector<bool> &mask,size_t index) const {
        auto root="model.layers."+std::to_string(index)+".";
        auto att=root+"self_attn.", mlp=root+"mlp.";
        auto n=norm(x,root+"input_layernorm",hidden);
        auto q=norm(project(n,att+"q_proj",heads*dim),att+"q_norm",dim);
        auto k=norm(project(n,att+"k_proj",kv*dim),att+"k_norm",dim);
        auto v=project(n,att+"v_proj",kv*dim);
        rotate(q);
        rotate(k);
        residual(x,project(attention(q,k,v,mask),att+"o_proj",hidden));
        n=norm(x,root+"post_attention_layernorm",hidden);
        auto gate=project(n,mlp+"gate_proj",intermediate);
        auto up=project(n,mlp+"up_proj",intermediate);
        for (size_t t=0;t<x.size();++t) for (size_t i=0;i<intermediate;++i) {
            float g=gate[t][i];
            gate[t][i]=g/(1+std::exp(-g))*up[t][i];
        }
        residual(x,project(gate,mlp+"down_proj",hidden));
    }
    Rows encode(Model model,const std::vector<uint32_t> &ids,const std::vector<bool> &mask) const {
        require(!ids.empty() && ids.size()<=1024 && ids.size()==mask.size() &&
                std::count(mask.begin(),mask.end(),true)>0,"invalid prompt");
        auto &emb=weights.at("model.embed_tokens.weight");
        require(emb.shape.size()==2 && emb.shape[1]==hidden,"embedding shape");
        Rows x,output(ids.size());
        for (auto id:ids) {
            require(id<emb.shape[0],"invalid token");
            x.push_back(emb.read(id*hidden,hidden));
        }
        bool z=model==Model::ZTurbo;
        for (size_t layer=1;layer<=(z?35u:27u);++layer) {
            block(x,mask,layer-1);
            if (!z && layer%9==0)
                for (size_t i=0;i<x.size();++i) output[i].insert(output[i].end(),x[i].begin(),x[i].end());
        }
        if (z) {
            output.clear();
            for (size_t i=0;i<x.size();++i) if (mask[i]) output.push_back(std::move(x[i]));
        }
        return output;
    }
};
} // namespace g9image
