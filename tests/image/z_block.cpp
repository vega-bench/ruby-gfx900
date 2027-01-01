#include "z_block.h"
#include "encoder.h"
#include <cstdio>
#include <unistd.h>
using namespace g9image;
using namespace g9image::z;

#ifdef G9_Z_TEST_GEMM
// Exercise the exact BLAS memory layout on a VM without a BLAS installation.
extern "C" void sgemm_(const char *a, const char *b, const int *m, const int *n, const int *k,
                       const float *alpha, const float *w, const int *lda, const float *x,
                       const int *ldb, const float *beta, float *y, const int *ldc) {
    require(*a=='T' && *b=='N' && *lda==*k && *ldb==*k && *ldc==*m &&
            *alpha==1 && *beta==0, "gemm arguments");
    for (int i=0; i<*n; ++i) for (int j=0; j<*m; ++j) {
        float dot = 0;
        for (int h=0; h<*k; ++h) dot += x[i * *k + h] * w[j * *k + h];
        y[i * *m + j] = dot;
    }
}
#endif

template<class F> void rejects(F f) {
    try { f(); } catch (const std::exception &) { return; }
    throw std::runtime_error("invalid block input accepted");
}

struct Fixture {
    char path[64] = "/tmp/z-block-XXXXXX";
    Weights w;
    Fixture() {
        int fd = mkstemp(path);
        require(fd >= 0, "mkstemp");
        close(fd);
    }
    ~Fixture() { std::remove(path); }
    void add(std::string name, Shape shape, const Vector &data) {
        std::ofstream f(path, std::ios::binary | std::ios::app);
        f.seekp(0, std::ios::end);
        auto bytes = data.size()*sizeof(float);
        w[name] = Tensor{path, "F32", shape, uint64_t(f.tellp()), bytes, 4};
        require(bool(f.write(reinterpret_cast<const char*>(data.data()), bytes)), "weight fixture");
    }
    void diag(std::string name, size_t rows, size_t cols, float gain) {
        Vector data(rows*cols);
        for (size_t j=0; j<std::min(rows,cols); ++j) data[j*cols+j] = gain;
        add(name + ".weight", {rows,cols}, data);
    }
};

void check(size_t d, bool mod) {
    Fixture fixture;
    auto &w = fixture.w;
    std::string name = mod ? (d==128 ? "noise_refiner.0" : "layers.0") : "context_refiner.0";
    std::string p = name + ".";
    for (auto norm : {"attention_norm1","attention_norm2","ffn_norm1","ffn_norm2"})
        fixture.add(p+norm+".weight", {d}, Vector(d,1));
    for (auto projection : {"to_q","to_k","to_v","to_out.0"})
        fixture.diag(p+"attention."+projection,d,d,1);
    fixture.add(p+"attention.norm_q.weight",{128},Vector(128,.25f));
    fixture.add(p+"attention.norm_k.weight",{128},Vector(128,.5f));
    fixture.diag(p+"feed_forward.w1",d*8/3,d,1);
    fixture.diag(p+"feed_forward.w3",d*8/3,d,-.25f);
    fixture.diag(p+"feed_forward.w2",d,d*8/3,1);
    Vector time;
    if (mod) {
        time.assign(d,.5f);
        fixture.diag(p+"adaLN_modulation.0",4*d,d,1);
        Vector bias(4*d);
        for (size_t j=0; j<d; ++j) {
            bias[d+j]=.25f;
            bias[2*d+j]=-.5f;
            bias[3*d+j]=-.125f;
        }
        fixture.add(p+"adaLN_modulation.0.bias",{4*d},bias);
    }
    Matrix x(2,Vector(d));
    for (size_t j=0; j<d; ++j) x[j%2][j] = j<128 ? 1 : -3;
    std::vector<Position> positions(2,Position{1,0,0});
    auto y = block(w,name,x,positions,time);

    // The two tokens occupy disjoint channels. Each head's self-score is
    // analytic, and different head energies distinguish head RMS from row RMS.
    auto inv = [](double energy){return 1/std::sqrt(energy+1e-5);};
    double scale = inv(d==128 ? .5 : 2.5)*(mod ? 1.5 : 1);
    for (size_t i=0; i<2; ++i) {
        std::vector<double> row(d);
        double energy = 0;
        for (size_t j=0; j<d; ++j) {
            double a = scale*(j<128 ? 1 : -3);
            double q = a*inv(a*a/2);
            double self = 1/(1+std::exp(-64*q*q*.125/std::sqrt(128.)));
            row[j] = a*(j%2==i ? self : 1-self);
            energy += row[j]*row[j];
        }
        double factor = inv(energy/d)*(mod ? std::tanh(.25) : 1);
        energy = 0;
        for (size_t j=0; j<d; ++j) {
            row[j] = x[i][j] + row[j]*factor;
            energy += row[j]*row[j];
        }
        auto skip = row;
        factor = inv(energy/d)*(mod ? .5 : 1);
        energy = 0;
        for (double &v : row) {
            v *= factor;
            v = -.25*v*v/(1+std::exp(-v));
            energy += v*v;
        }
        factor = inv(energy/d)*(mod ? std::tanh(-.125) : 1);
        for (size_t j=0; j<d; ++j)
            require(std::abs(y[i][j] - (skip[j]+factor*row[j])) < 2e-5, "block mismatch");
    }
    rejects([&]{ block(w,name,x,positions,Vector(1)); });
    rejects([&]{ block(w,name,x,{},time); });
    auto malformed = x;
    malformed[0][0] = INFINITY;
    rejects([&]{ block(w,name,malformed,positions,time); });
    malformed[0].clear();
    rejects([&]{ block(w,name,malformed,positions,time); });
    w.at(p+"attention.norm_q.weight").shape = {64};
    rejects([&]{ block(w,name,x,positions,time); });
}

int main() {
    check(128,false);
    check(128,true);
    check(256,true);
    Fixture fixture;
    Vector weights(1025*3);
    weights[3073] = .75f;
    fixture.add("wide.weight",{1025,3},weights);
    auto y = linear(fixture.w,"wide",{{1,2,3},{2,-4,5}});
    Encoder encoder{fixture.w};
    require(encoder.project({{1,2,3},{2,-4,5}},"wide",1025)==y,"encoder partial panel");
    rejects([&]{encoder.project({{1,2,3},{1}},"wide",1025);});
    rejects([&]{encoder.project({{1,2,3}},"wide",1024);});
    // Adding individual ones to 4096 squared loses each one in FP32.
    constexpr size_t width=2560;
    fixture.add("gain.weight",{width},Vector(width,1));
    Vector grouped(width*2,1);
    grouped[0]=4096;
    auto normalized=encoder.norm({grouped},"gain",width);
    require(normalized[0][width]==1.f/std::sqrt(1.f+1e-6f),"independent RMS group");
#ifdef G9_Z_ENCODER_RMS
    float mean=float((4096.0*4096.0+width-1)/width);
    require(normalized[0][1]==1.f/std::sqrt(mean+1e-6f),"RMS small contributions");
#endif
    rejects([&]{encoder.norm({{1,2}},"gain",width);});
    require(y[0][1024]==1.5f && y[1][1024]==-3, "partial panel");
}
