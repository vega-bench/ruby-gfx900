// Offline CPU simulation of the comparison graph. No HIP headers or runtime.
#define G9_Z_HOST_TEST
#include "z_hip_block.hip"
#include "z_block.h"
#include <cstdio>
#include <random>
#include <unistd.h>
using namespace g9image;
using namespace g9image::z;
using namespace g9image::z::probe;

namespace {
struct Temporary {
    char path[64]="/tmp/z-hip-host-XXXXXX";
    Temporary() {
        int fd=mkstemp(path);
        require(fd>=0,"temporary test file");
        close(fd);
    }
    ~Temporary() { std::remove(path); }
};

template<class F> void rejects(F f) {
    try { f(); } catch (const std::exception &) { return; }
    throw std::runtime_error("invalid fixture accepted");
}

void positions() {
    Temporary file;
    std::vector<int32_t> coords;
    for (int i=0; i<1024; ++i) coords.insert(coords.end(),{33,i/32,i%32});
    for (int i=1; i<=32; ++i) coords.insert(coords.end(),{i,0,0});
    auto save=[&](const std::string &key,int rows) {
        std::ofstream out(file.path,std::ios::binary);
        std::string h=Json{{key,{{"dtype","I32"},{"shape",{rows,3}},{"data_offsets",{0,rows*12}}}}}.dump();
        uint64_t n=h.size();
        out.write(reinterpret_cast<char*>(&n),8);
        out.write(h.data(),h.size());
        out.write(reinterpret_cast<char*>(coords.data()),rows*12);
        require(bool(out),"fixture write");
    };
    save("positions",1056);
    rejects([&]{ inspect(file.path); });
    auto t=inputs_header(file.path).at("positions");
    rejects([&]{ t.read(0,1); });
    require(read_positions(t).size()==1056,"coordinates");
    coords.back()=-1;
    save("positions",1056);
    rejects([&]{ read_positions(inputs_header(file.path).at("positions")); });
    save("positions",1055);
    rejects([&]{ inputs_header(file.path); });
    rejects([&]{ read_positions(t); });
    save("hidden",1056);
    rejects([&]{ inputs_header(file.path); });
}

void synthetic(unsigned n,unsigned d) {
    Fixture f;
    Temporary file;
    std::ofstream out(file.path,std::ios::binary);
    std::mt19937 rng(17);
    std::uniform_real_distribution<float> sample(-.25f,.25f);
    Weights w;
    for (const auto &[name,shape] : inventory(d)) {
        size_t count=shape.front()*(shape.size()==1 ? 1 : shape.back());
        Vector values(count);
        for (auto &v : values) v=sample(rng)+(name.find("norm")!=std::string::npos ? 1 : 0);
        Tensor t{file.path,"F32",shape,uint64_t(out.tellp()),count*4,4};
        out.write(reinterpret_cast<char*>(values.data()),count*4);
        f.params.emplace(name,t);
        w.emplace("layers.0."+name,t);
    }
    out.close();
    require(bool(out),"synthetic weights");
    Matrix x(n,Vector(d));
    for (unsigned i=0; i<n; ++i) {
        f.pos.push_back({33,i/32,i%32});
        for (auto &value : x[i]) value=sample(rng);
        f.hidden.insert(f.hidden.end(),x[i].begin(),x[i].end());
    }
    for (unsigned j=0; j<d; ++j) f.time.push_back(sample(rng));
    auto expected=block(w,"layers.0",std::move(x),f.pos,f.time);
    for (const auto &row : expected) f.cpu.insert(f.cpu.end(),row.begin(),row.end());
    size_t bytes=0;
    auto result=evaluate(f,d,bytes);
    Error e=compare(result,f.cpu);
    std::printf("%u x %u bytes=%zu rel-L2=%.9g relative-peak=%.9g\n",n,d,bytes,e.relative_l2,e.relative_peak);
    require(passes(e) && bytes>0,"synthetic mismatch");
    Vector workspace(bytes/sizeof(float));
    size_t reused=0;
    require(evaluate(f,d,reused,workspace.data(),bytes)==result && reused==bytes,"workspace reuse");
    rejects([&]{ evaluate(f,d,reused,workspace.data(),bytes-1); });
    // Cache the immutable FP32 panels once in a separate arena and evaluate
    // twice without any accessible backing file.
    size_t weight_bytes=0;
    for (const auto &entry : f.params) weight_bytes+=entry.second.bytes;
    Vector cache(weight_bytes/sizeof(float));
    Arena cached_arena(cache.data(),weight_bytes);
    Profile stats;
    auto params=stage(cached_arena,f.params,d,&stats);
    require(stats.weight_bytes==weight_bytes && cached_arena.bytes==weight_bytes,"resident size");
    auto saved=f.params;
    f.params.clear();
    for (int replay=0; replay<2; ++replay) {
        auto cached=evaluate(f,d,reused,workspace.data(),bytes-weight_bytes,&params,&stats);
        require(cached==result && reused==bytes-weight_bytes && stats.weight_bytes==weight_bytes,
                "cached weight mismatch");
    }
    f.params=std::move(saved);
    f.params.at("attention.norm_q.weight").shape={64};
    rejects([&]{ evaluate(f,d,bytes); });
}

void tile_test(bool transpose) {
    // Multi-tile M, N and K tails, padded strides and nonzero bias.
    constexpr int m=65, n=77, k=35, sa=49, sb=89, sc=91;
    Vector a(m*sa), b((transpose ? n : k)*sb), c(m*sc,-99), bias(n);
    for (size_t i=0; i<a.size(); ++i) a[i]=float(int(i%31)-15)/32;
    for (size_t i=0; i<b.size(); ++i) b[i]=float(int(i%29)-14)/16;
    for (int i=0; i<n; ++i) bias[i]=i/8.f;
    for (int r=0; r<m; r+=64) for (int col=0; col<n; col+=64) {
        Tile64 tile;
        float dots[16][16][4][4]={};
        for (int start=0; start<k; start+=16) {
            for (int y=0; y<16; ++y) for (int x=0; x<16; ++x)
                tile.load(x,y,r,col,start,m,n,k,a.data(),sa,b.data(),sb,transpose);
            for (int y=0; y<16; ++y) for (int x=0; x<16; ++x)
                tile.accumulate(x,y,dots[y][x]);
        }
        for (int y=0; y<16; ++y) for (int x=0; x<16; ++x)
            Tile64::store(x,y,r,col,m,n,c.data(),sc,.5f,bias.data(),dots[y][x]);
    }
    for (int i=0; i<m; ++i) for (int j=0; j<sc; ++j) {
        float dot=0;
        if (j<n) for (int t=0; t<k; ++t)
            dot+=a[i*sa+t]*b[transpose ? j*sb+t : t*sb+j];
        require(c[i*sc+j]==(j<n ? dot*.5f+bias[j] : -99.f),"wide GEMM mismatch");
    }
}

void projection_test() {
    // Both dimensions cross a tile boundary. Non-unit strides, a K tail
    // relative to the old 16-wide microtile, and sentinel padding catch
    // accidental reads or writes outside the logical matrix.
    constexpr int m=131,n=135,k=40,sa=48,sb=52,sc=143;
    Vector a(m*sa),b(n*sb),out(m*sc,-999),reference=out;
    for (size_t i=0;i<a.size();++i) a[i]=float(int(i%59)-29)/32;
    for (size_t i=0;i<b.size();++i) b[i]=float(int(i%89)-44)/64;
    for (int i=0;i<m;++i) for (int j=0;j<n;++j) {
        float dot=0;
        for (int t=0;t<k;++t) dot+=a[i*sa+t]*b[j*sb+t];
        reference[i*sc+j]=dot;
    }
    for (int r=0;r<m;r+=128) for (int c=0;c<n;c+=128) {
        Projection128 tile;
        float dots[16][16][8][8]={};
        for (int start=0;start<k;start+=8) {
            for (int y=0;y<16;++y) for (int x=0;x<16;++x)
                tile.load(x,y,r,c,start,m,n,a.data(),sa,b.data(),sb);
            for (int y=0;y<16;++y) for (int x=0;x<16;++x)
                tile.accumulate(x,y,dots[y][x]);
        }
        for (int y=0;y<16;++y) for (int x=0;x<16;++x)
            Projection128::store(x,y,r,c,m,n,out.data(),sc,dots[y][x]);
    }
    require(out==reference,"projection changed output");
}

void batch_test() {
    // Crossing the 320-query limit requires a second product with a shorter
    // head stride and a nonzero offset into every input and output row.
    constexpr int n=337, d=256;
    constexpr size_t capacity=size_t(n)*query_chunk*(d/128);
    Vector q(n*d),k(n*d),v(n*d),scores(capacity+1,-7),expected(n*d),actual(n*d);
    for (int i=0; i<n*d; ++i) {
        q[i]=float((i*31)%47-23)/32;
        k[i]=float((i*11)%41-20)/32;
        v[i]=float((i*5)%59-29)/32;
    }
    rejects([&]{ batch_attention(n,d,q.data(),k.data(),v.data(),scores.data(),
                                 capacity-1,actual.data()); });
    for (int h=0; h<d; h+=128) for (int row=0; row<n; row+=64) {
        int count=std::min(64,n-row);
        product(count,n,128,q.data()+row*d+h,d,k.data()+h,d,scores.data(),n,true,1/std::sqrt(128.f));
        softmax(count,scores.data(),n);
        product(count,128,n,scores.data(),n,v.data()+h,d,expected.data()+row*d+h,d,false);
    }
    batch_attention(n,d,q.data(),k.data(),v.data(),scores.data(),capacity,actual.data());
    require(scores.back()==-7,"Z batch overrun");
    require(passes(compare(actual,expected)),"Z batch mismatch");
#ifndef G9_Z_BLAS
    require(actual==expected,"Z batch changed scalar order");
#endif
}

void limits() {
    auto shapes=inventory(3840);
    uint64_t total=0;
    for (const auto &[name,shape] : shapes)
        total+=4*shape.front()*(shape.size()==1 ? 1 : shape.back());
    require(shapes.size()==15 && total==723641344,"checkpoint sizes");
    require(passes({1e-4,1e-3}) && !passes({1.01e-4,0}) && !passes({0,1.01e-3}),"limits");
    rejects([]{ compare({0},{0}); });
    rejects([]{ compare({INFINITY},{1}); });
    rejects([]{ compare({1},{NAN}); });
    rejects([]{ compare({1},{1,2}); });
    Arena arena;
    rejects([&]{ arena.alloc(0); });
    rejects([&]{ arena.alloc(3840*10240+1); });
}
} // namespace

int main(int argc,char **argv) try {
    require(argc==1 || argc==6,"expected no args or fixture, reference and three shard paths");
#ifndef G9_Z_BLAS
    (void)argv;
    require(argc==1,"full CPU fixture needs G9_Z_BLAS");
#endif
    positions();
    limits();
    projection_test();
    batch_test();
    tile_test(false);
    tile_test(true);
    synthetic(3,128);
    synthetic(65,256);

#ifdef G9_Z_BLAS
    if (argc==6) {
        auto f=load(argv[1],argv[2],{argv[3],argv[4],argv[5]});
        require(passes(compare(f.cpu,f.reference)),"Z baseline mismatch");
        size_t bytes=0;
        auto actual=evaluate(f,3840,bytes);
        auto native=compare(actual,f.cpu), pinned=compare(actual,f.reference);
        std::printf("host 1056 x 3840 bytes=%zu native=%.9g/%.9g pinned=%.9g/%.9g\n",
                    bytes,native.relative_l2,native.relative_peak,pinned.relative_l2,pinned.relative_peak);
        require(passes(native) && passes(pinned),"Z full host block mismatch");
    }
#endif
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr,"Z CPU block test failed: %s\n",e.what());
    return 1;
}
