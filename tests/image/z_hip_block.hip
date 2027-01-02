// Joint block kernels with a CPU test backend. The caller supplies device selection,
// exclusive ownership and supervision.
#include "z_hip_fixture.h"
#include <memory>
#ifndef G9_Z_HOST_TEST
#include <hip/hip_runtime.h>
#endif

#include <chrono>
#include <cstdlib>
#include <cstdio>
#include "z_hip_tiles.h"
#include "z_hip_projection.h"

namespace g9image::z::probe {
#ifdef G9_Z_HOST_TEST
#define Z_KERNEL static void
#define Z_EACH(n) for (int i=0; i<(n); ++i)
#define Z_RUN(fn,n,...) fn(n,__VA_ARGS__)
#else
static void check(hipError_t code) {
    if (code!=hipSuccess) throw std::runtime_error(hipGetErrorString(code));
}
#define Z_KERNEL __global__ void
#define Z_EACH(n) for (int i=blockIdx.x*blockDim.x+threadIdx.x; i<(n); i+=gridDim.x*blockDim.x)
#define Z_RUN(fn,n,...) do { hipLaunchKernelGGL(fn,dim3(((n)+127)/128),dim3(128),0,0,n,__VA_ARGS__); check(hipGetLastError()); } while (0)
#endif

inline bool flag(const char *name) {
    const char *v=std::getenv(name);
    if (!v || !std::strcmp(v,"0")) return false;
    require(!std::strcmp(v,"1"),std::string("bad setting: ")+name);
    return true;
}

struct Profile {
    using Clock=std::chrono::steady_clock;
    Clock::time_point last=Clock::now();
    double read=0, upload=0, input=0, project=0, attention=0, ffn=0, download=0;
    size_t weight_bytes=0;
    void mark(double &bucket,bool sync=false) {
#ifdef G9_Z_HOST_TEST
        (void)sync;
#else
        if (sync) check(hipDeviceSynchronize());
#endif
        auto now=Clock::now();
        bucket+=std::chrono::duration<double>(now-last).count();
        last=now;
    }
    void report(unsigned forward,size_t allocated,double seconds) const {
        auto line=Json{{"z_forward",forward},{"device_allocated_bytes",allocated},
            {"weight_bytes",weight_bytes},{"read_s",read},{"upload_s",upload},
            {"inputs_s",input},{"qkv_s",project},{"attention_s",attention},
            {"ffn_s",ffn},{"download_s",download},{"joint_wall_s",seconds}}.dump();
        std::fprintf(stderr,"%s\n",line.c_str());
    }
};

using Parameters=std::map<std::string,float*>;

struct Arena {
    std::vector<float*> owned;
    size_t bytes=0;
    float *workspace;
    size_t capacity;
    explicit Arena(float *base=nullptr,size_t limit=0) : workspace(base), capacity(limit) {
        owned.reserve(32);
    }
    Arena(const Arena&)=delete;
    Arena& operator=(const Arena&)=delete;
    float *alloc(size_t count) {
        require(count && count<=3840*10240 && bytes+count*4<=size_t(1)<<30,"block allocation bound");
        if (workspace) {
            require(bytes+count*sizeof(float)<=capacity,"workspace capacity");
            auto p=workspace+bytes/sizeof(float);
            bytes+=count*sizeof(float);
            return p;
        }
        float *p=nullptr;
#ifdef G9_Z_HOST_TEST
        p=new float[count];
#else
        check(hipMalloc(reinterpret_cast<void**>(&p),count*sizeof(float)));
#endif
        bytes+=count*sizeof(float);
        owned.push_back(p);
        return p;
    }
    void release(bool checked) {
        while (!owned.empty()) {
            auto p=owned.back();
            owned.pop_back();
#ifdef G9_Z_HOST_TEST
            (void)checked;
            delete[] p;
#else
            auto status=hipFree(p);
            if (checked) check(status);
#endif
        }
    }
    ~Arena() { release(false); }
    static void copy(float *to, const Vector &x) {
#ifdef G9_Z_HOST_TEST
        std::copy(x.begin(),x.end(),to);
#else
        check(hipMemcpy(to,x.data(),x.size()*sizeof(float),hipMemcpyHostToDevice));
#endif
    }
    float *upload(const Vector &x) {
        auto p=alloc(x.size());
        copy(p,x);
        return p;
    }
    float *upload(const Tensor &t,Profile *timing) {
        size_t count=t.bytes/4;
        float *p=alloc(count);
        for (size_t i=0; i<count; i+=1u<<22) {
            if (timing) timing->last=Profile::Clock::now();
            auto panel=t.read(i,std::min<size_t>(1u<<22,count-i));
            if (timing) timing->mark(timing->read);
            copy(p+i,panel);
            if (timing) timing->mark(timing->upload);
        }
        if (timing) timing->weight_bytes+=t.bytes;
        return p;
    }
};

// A and C are row-major with arbitrary strides. B holds checkpoint rows
// or K rows for A B^T, and interleaved V rows for the plain A B product.
#ifndef G9_Z_HOST_TEST
#ifdef G9_Z_PANEL_SUM
__global__ void modulation_product(int count,const float *x,const float *w,int stride,
                                   const float *bias,float *out) {
    Z_EACH(count) out[i]=modulation256(x,w+i*stride)+bias[i];
}
#endif

__global__ void tiled(int m,int n,int k,const float *a,int sa,const float *b,int sb,
                      float *c,int sc,bool transpose,float alpha,const float *bias) {
    __shared__ float left[16][16], right[16][17];
    int tx=threadIdx.x, ty=threadIdx.y;
    int row=blockIdx.y*16+ty, col=blockIdx.x*16+tx;
    float dot=0;
    for (int offset=0; offset<k; offset+=16) {
        left[ty][tx]=(row<m && offset+tx<k) ? a[row*sa+offset+tx] : 0;
        if (transpose) {
            int r=blockIdx.x*16+ty;
            right[tx][ty]=(r<n && offset+tx<k) ? b[r*sb+offset+tx] : 0;
        } else {
            right[ty][tx]=(offset+ty<k && col<n) ? b[(offset+ty)*sb+col] : 0;
        }
        __syncthreads();
        for (int j=0; j<16; ++j) dot+=left[ty][j]*right[j][tx];
        __syncthreads();
    }
    if (row<m && col<n) c[row*sc+col]=dot*alpha+(bias ? bias[col] : 0);
}
#endif

static void product(int m,int n,int k,const float *a,int sa,const float *b,int sb,
                    float *c,int sc,bool transpose=true,float alpha=1,const float *bias=nullptr) {
#if defined(G9_Z_HOST_TEST) && defined(G9_Z_BLAS)
    // Optional CPU reference path for the full-size checkpoint fixture.
    const float zero=0;
    sgemm_(transpose ? "T" : "N","N",&n,&m,&k,&alpha,b,&sb,a,&sa,&zero,c,&sc);
    if (bias) for (int row=0; row<m; ++row) for (int col=0; col<n; ++col)
        c[row*sc+col]+=bias[col];
#elif defined(G9_Z_HOST_TEST)
    for (int row=0; row<m; ++row) for (int col=0; col<n; ++col) {
        float dot=0;
        for (int j=0; j<k; ++j)
            dot+=a[row*sa+j]*b[transpose ? col*sb+j : j*sb+col];
        c[row*sc+col]=dot*alpha+(bias ? bias[col] : 0);
    }
#else
#ifdef G9_Z_PANEL_SUM
    if (m==1 && k==256 && transpose && alpha==1.f && bias && (n==1024 || n==15360)) {
        Z_RUN(modulation_product,n,a,b,sb,bias,c);
        return;
    }
#endif
    static const bool wide=flag("G9_Z_WIDE_GEMM");
    static const bool large=flag("G9_Z_GEMM128");
    if (large && transpose && m>=128 && n>=3840 && k>=3840 && k%8==0 &&
        alpha==1.f && !bias)
        hipLaunchKernelGGL(project128,dim3((n+127)/128,(m+127)/128),dim3(16,16),0,0,
                           m,n,k,a,sa,b,sb,c,sc);
    else if (wide && m>=32 && n>=64)
        hipLaunchKernelGGL(wide_product,dim3((n+63)/64,(m+63)/64),dim3(16,16),0,0,
                           m,n,k,a,sa,b,sb,c,sc,transpose,alpha,bias);
    else
        hipLaunchKernelGGL(tiled,dim3((n+15)/16,(m+15)/16),dim3(16,16),0,0,
                           m,n,k,a,sa,b,sb,c,sc,transpose,alpha,bias);
    check(hipGetLastError());
#endif
}

Z_KERNEL modulate(int count,float *x,int d) {
    Z_EACH(count) x[i]=(i/d)%2 ? tanhf(x[i]) : 1+x[i];
}

// A row is a single head for Q/K and the full width for block RMS.
// Compute the row norm before writing to allow in-place Q/K and residuals.
Z_KERNEL normalize(int count,int d,const float *x,const float *weight,
                   const float *factor,float *y,bool residual) {
    Z_EACH(count) {
        double sum=0;
        for (int j=0; j<d; ++j) {
            float v=x[i*d+j];
            sum+=double(v)*v;
        }
        float inv=1.0/sqrt(sum/d+1e-5f);
        for (int j=0; j<d; ++j) {
            float v=(x[i*d+j]*inv)*weight[j]*(factor ? factor[j] : 1);
            y[i*d+j]=residual ? y[i*d+j]+v : v;
        }
    }
}

Z_KERNEL rotary(int count,float *x,int d,const float *table) {
#if defined(G9_Z_SEPARATE_ROTARY) && !defined(G9_Z_HOST_TEST)
    // Isolate the two complex products from the final addition or subtraction.
    // Keep the projection and attention dot products unchanged.
#pragma clang fp contract(off)
#endif
    Z_EACH(count) {
        int index=2*i, base=(index/d)*128+index%128;
        float a=x[index], b=x[index+1], c=table[base], s=table[base+1];
        x[index]=a*c-b*s;
        x[index+1]=a*s+b*c;
    }
}

Z_KERNEL softmax(int count,float *scores,int n) {
    Z_EACH(count) {
        float *p=scores+i*n;
        float peak=p[0];
        for (int j=1; j<n; ++j) peak=fmaxf(peak,p[j]);
        double sum=0;
        for (int j=0; j<n; ++j) sum+=(p[j]=expf(p[j]-peak));
        for (int j=0; j<n; ++j) p[j]/=sum;
    }
}

Z_KERNEL swiglu(int count,float *x,const float *gate) {
    Z_EACH(count) x[i]=(x[i]/(1+expf(-x[i])))*gate[i];
}
#undef Z_KERNEL
#undef Z_EACH

// During attention FFN scratch A is idle. Store 5 x 64 queries per
// head there, reusing the exact same allocation later for W1 output.
constexpr int query_chunk=320;
inline size_t batch_stride(int n,int count) { return size_t(n)*count; }

#ifdef G9_Z_HOST_TEST
static void batched(int n,int d,int row,int count,const float *q,const float *k,
                    const float *v,float *scores,float *out) {
    for (int head=0; head<d/128; ++head) {
        auto panel=scores+head*batch_stride(n,count);
        int offset=row*d+head*128;
        product(count,n,128,q+offset,d,k+head*128,d,panel,n,true,1/std::sqrt(128.f));
    }
    softmax(count*(d/128),scores,n);
    for (int head=0; head<d/128; ++head) {
        auto panel=scores+head*batch_stride(n,count);
        product(count,128,n,panel,n,v+head*128,d,out+row*d+head*128,d,false);
    }
}
#else
// Grid Z selects a head. Grid Y selects one of the five query tiles.
// Q/K/V and outputs have interleaved heads, scores have contiguous rows.
template<bool score>
__global__ G9_Z_PRODUCT_BOUNDS void attention_product(int n,int d,int row,int count,const float *a,
                                  const float *b,float *out,float scale) {
    const int head=blockIdx.z, x=threadIdx.x, y=threadIdx.y;
    const int r=blockIdx.y*64, c=blockIdx.x*64;
    const int offset=row*d+head*128, panel=head*count*n;
    const int width=score ? n : 128, inner=score ? 128 : n;
    a+=score ? offset : panel;
    b+=head*128;
    out+=score ? panel : offset;
    __shared__ Tile64 tile;
    TileProduct product;
    for (int t=0; t<inner; t+=16) {
        tile.load(x,y,r,c,t,count,width,inner,a,score ? d : n,b,d,score);
        __syncthreads();
        product.step(tile,x,y,t,inner);
        __syncthreads();
    }
    Tile64::store(x,y,r,c,count,width,out,score ? n : d,scale,nullptr,product.dots);
}

// One group per row. Keep the baseline left-to-right FP64 denominator
// and divide in FP64. Exponential and peak work use coalesced reads.
__global__ void row_softmax(float *scores,int n) {
    __shared__ float values[1536], peaks[128];
    __shared__ double total;
    int lane=threadIdx.x;
    float *p=scores+blockIdx.x*n;
    float peak=p[0];
    for (int j=lane; j<n; j+=128) {
        float value=p[j];
        values[j]=value;
        peak=fmaxf(peak,value);
    }
    peaks[lane]=peak;
    __syncthreads();
    for (int stride=64; stride>0; stride/=2) {
        if (lane<stride) peaks[lane]=fmaxf(peaks[lane],peaks[lane+stride]);
        __syncthreads();
    }
    for (int j=lane; j<n; j+=128) values[j]=expf(values[j]-peaks[0]);
    __syncthreads();
    if (lane==0) {
        double sum=0;
        for (int j=0; j<n; ++j) sum+=values[j];
        total=sum;
    }
    __syncthreads();
    for (int j=lane; j<n; j+=128) p[j]=values[j]/total;
}

static void batched(int n,int d,int row,int count,const float *q,const float *k,
                    const float *v,float *scores,float *out) {
    dim3 grid((n+63)/64,(count+63)/64,d/128);
    hipLaunchKernelGGL(attention_product<true>,grid,dim3(16,16),0,0,
                       n,d,row,count,q,k,scores,1/std::sqrt(128.f));
    check(hipGetLastError());
    hipLaunchKernelGGL(row_softmax,dim3(count*(d/128)),dim3(128),0,0,scores,n);
    check(hipGetLastError());
    grid.x=2;
    hipLaunchKernelGGL(attention_product<false>,grid,dim3(16,16),0,0,
                       n,d,row,count,scores,v,out,1.f);
    check(hipGetLastError());
}
#endif

static void batch_attention(int n,int d,const float *q,const float *k,const float *v,
                            float *scores,size_t capacity,float *out) {
    require(n>0 && n<=1536 && d>0 && d<=3840 && d%128==0 &&
            batch_stride(n,std::min(n,query_chunk))*(d/128)<=capacity,"Z attention scratch");
    for (int row=0; row<n; row+=query_chunk)
        batched(n,d,row,std::min(n-row,query_chunk),q,k,v,scores,out);
}

static Parameters stage(Arena &arena,const Weights &params,int d,Profile *timing=nullptr) {
    Parameters w;
    for (const auto &[name,shape] : inventory(d)) {
        const auto &t=params.at(name);
        size_t count=shape.front()*(shape.size()==2 ? shape.back() : 1);
        require(t.shape==shape && t.dtype=="F32" && t.width==4 && t.bytes==count*4,"Z probe weight");
        w[name]=arena.upload(t,timing);
    }
    return w;
}

static Vector evaluate(const Fixture &f,int d,size_t &bytes,float *base=nullptr,size_t capacity=0,
                       const Parameters *cached=nullptr,Profile *timing=nullptr) {
    const int n=int(f.pos.size()), ff=d*8/3;
    require(n>0 && n<=1536 && (d==128 || d==256 || d==3840) && f.hidden.size()==size_t(n*d) &&
            f.time.size()==size_t(std::min(d,256)), "Z probe input");
    Vector table;
    table.reserve(n*128);
    for (auto pos : f.pos) {
        Vector basis(128);
        for (int j=0; j<128; j+=2) basis[j]=1;
        rotate(basis,pos);
        table.insert(table.end(),basis.begin(),basis.end());
    }
    Arena arena(base,capacity);
    Parameters streamed;
    if (!cached) streamed=stage(arena,f.params,d,timing);
    const auto &w=cached ? *cached : streamed;
    if (timing) timing->last=Profile::Clock::now();
    auto x=arena.upload(f.hidden), time=arena.upload(f.time), pair=arena.upload(table);
    auto factors=arena.alloc(4*d), norm=arena.alloc(n*d), out=arena.alloc(n*d);
    auto q=arena.alloc(n*d), k=arena.alloc(n*d), v=arena.alloc(n*d), attended=arena.alloc(n*d);
    auto tile=arena.alloc(64*n), a=arena.alloc(n*ff), b=arena.alloc(n*ff);
    if (timing) timing->mark(timing->input,true);
    int td=int(f.time.size());
    product(1,4*d,td,time,td,w.at("adaLN_modulation.0.weight"),td,factors,4*d,true,1,
            w.at("adaLN_modulation.0.bias"));
    Z_RUN(modulate,4*d,factors,d);
    Z_RUN(normalize,n,d,x,w.at("attention_norm1.weight"),factors,norm,false);
    product(n,d,d,norm,d,w.at("attention.to_q.weight"),d,q,d);
    product(n,d,d,norm,d,w.at("attention.to_k.weight"),d,k,d);
    product(n,d,d,norm,d,w.at("attention.to_v.weight"),d,v,d);
    const float *none=nullptr;
    Z_RUN(normalize,n*d/128,128,q,w.at("attention.norm_q.weight"),none,q,false);
    Z_RUN(normalize,n*d/128,128,k,w.at("attention.norm_k.weight"),none,k,false);
    Z_RUN(rotary,n*d/2,q,d,pair);
    Z_RUN(rotary,n*d/2,k,d,pair);
    if (timing) timing->mark(timing->project,true);
    if (flag("G9_Z_BATCH_ATTENTION")) {
        batch_attention(n,d,q,k,v,a,size_t(n)*ff,attended);
    } else for (int h=0; h<d; h+=128) for (int row=0; row<n; row+=64) {
        int count=std::min(n-row,64);
        product(count,n,128,q+row*d+h,d,k+h,d,tile,n,true,1/std::sqrt(128.f));
        Z_RUN(softmax,count,tile,n);
        product(count,128,n,tile,n,v+h,d,attended+row*d+h,d,false);
    }
    product(n,d,d,attended,d,w.at("attention.to_out.0.weight"),d,out,d);
    Z_RUN(normalize,n,d,out,w.at("attention_norm2.weight"),factors+d,x,true);
    if (timing) timing->mark(timing->attention,true);
    Z_RUN(normalize,n,d,x,w.at("ffn_norm1.weight"),factors+2*d,norm,false);
    product(n,ff,d,norm,d,w.at("feed_forward.w1.weight"),d,a,ff);
    product(n,ff,d,norm,d,w.at("feed_forward.w3.weight"),d,b,ff);
    Z_RUN(swiglu,n*ff,a,b);
    product(n,d,ff,a,ff,w.at("feed_forward.w2.weight"),ff,out,d);
    Z_RUN(normalize,n,d,out,w.at("ffn_norm2.weight"),factors+3*d,x,true);
    if (timing) timing->mark(timing->ffn,true);
    Vector result(n*d);
#ifdef G9_Z_HOST_TEST
    std::copy_n(x,result.size(),result.begin());
#else
    check(hipMemcpy(result.data(),x,result.size()*sizeof(float),hipMemcpyDeviceToHost));
#endif
    if (timing) timing->mark(timing->download);
    bytes=arena.bytes;
    arena.release(true);
    return result;
}
#undef Z_RUN

#ifndef G9_Z_HOST_TEST
// Future supervisor entry point. The caller owns admission, device selection,
// both leases, independent monitoring and post-run cleanup verification.
std::array<Error,2> compare_first(const std::string &dir,const std::string &reference,
                                  const std::array<std::string,3> &shards,size_t &bytes) {
    Fixture f=load(dir,reference,shards);
    require(passes(compare(f.cpu,f.reference)),"Z baseline mismatch");
    auto out=evaluate(f,3840,bytes);
    return {compare(out,f.cpu),compare(out,f.reference)};
}
#endif
} // namespace g9image::z::probe
