#include "z_attention.h"
#include <cstdio>
#include <limits>
using namespace g9image::z;

static void check(bool condition) {
    if (!condition) throw std::runtime_error("attention check failed");
}

template<class F> void rejects(F f) {
    try { f(); } catch (const std::invalid_argument &) { return; }
    throw std::runtime_error("invalid input accepted");
}
void emit(const Vector &x) {
    if (std::fwrite(x.data(),sizeof(float),x.size(),stdout)!=x.size())
        throw std::runtime_error("write");
}
int main(int argc,char **) {
    Layout a(64,17), b(128,512), c(2,33);
    check(a.caption.size()==32 && a.caption.back()[0]==32 && a.image.size()==1024);
    check((a.image.back()==Position{33,31,31}));
    check(b.image.size()==4096 && b.image[0][0]==513);
    check(c.caption.size()==64 && c.image.size()==32 && c.image[1]==Position{});
    rejects([]{ Layout bad(63,1); });
    rejects([]{ Layout bad(64,513); });
    rejects([]{ time_features(std::numeric_limits<float>::quiet_NaN()); });
    std::vector<Position> pos{{33,0,0},{33,7,3},{33,31,31},{1,0,0},{32,0,0}};
    Matrix q(5,Vector(256)), k=q, v=q;
    for (size_t i=0;i<5;++i) for(size_t d=0;d<256;++d) {
        q[i][d]=(int((i*37+d*11)%31)-15)/16.f;
        k[i][d]=(int((i*19+d*7)%29)-14)/16.f;
        v[i][d]=(int((i*13+d*5)%23)-11)/16.f;
    }
    Matrix out=attention(q,k,v,pos);
    rejects([&]{ attention({},k,v,pos); });
    auto broken=v;
    broken.front().pop_back();
    rejects([&]{ attention(q,k,broken,pos); });
    broken=v;
    broken[1][1]=INFINITY;
    rejects([&]{ attention(q,k,broken,pos); });
    Matrix zero(5,Vector(256));
    auto mean=attention(zero,zero,v,pos);
    for (size_t d=0;d<256;++d)
        check(std::abs(mean[0][d]-(v[0][d]+v[1][d]+v[2][d]+v[3][d]+v[4][d])/5)<1e-6f);
    if (argc>1) {
        emit(time_features(.375f));
        for (const auto &row:out) emit(row);
    }
}
