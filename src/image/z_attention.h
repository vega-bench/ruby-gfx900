#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>
#if defined(G9_Z_BLAS) && !defined(G9_Z_TEST_GEMM)
extern "C" void sgemm_(const char*, const char*, const int*, const int*, const int*,
                       const float*, const float*, const int*, const float*, const int*,
                       const float*, float*, const int*);
#endif

namespace g9image::z {
using Position = std::array<unsigned, 3>;
using Vector = std::vector<float>;

// Single-image, non-omni Z-Image Turbo. Caption padding keeps its position
// and participates in attention after the learned pad token is substituted.
struct Layout {
    std::vector<Position> image, caption;
    size_t active;
    Layout(unsigned side, unsigned tokens) : active(tokens) {
        if (!side || side > 128 || side % 2 || !tokens || tokens > 512)
            throw std::invalid_argument("Z layout");
        unsigned n = (tokens + 31) / 32 * 32;
        for (unsigned i = 1; i <= n; ++i) caption.push_back({i, 0, 0});
        for (unsigned y = 0; y < side / 2; ++y)
            for (unsigned x = 0; x < side / 2; ++x) image.push_back({n+1, y, x});
        image.resize((image.size()+31)/32*32, Position{});
    }
};

inline Vector time_features(float t) {
    if (!(t >= 0 && t <= 1)) throw std::invalid_argument("Z timestep");
    Vector result(256);
    for (unsigned i = 0; i < 128; ++i) {
        float a = (1000.f*t)*std::exp(-std::log(10000.f)*i/128);
        result[i] = std::cos(a);
        result[128+i] = std::sin(a);
    }
    return result;
}

// Interleaved complex pairs, unlike the split halves in the text encoder.
inline void rotate(Vector &row, Position p) {
    if (row.empty() || row.size()%128 || row.size()>3840 ||
        p[0]>=1536 || p[1]>=512 || p[2]>=512)
        throw std::invalid_argument("Z rotary shape");
    constexpr unsigned widths[] = {32,48,48};
    size_t offset = 0;
    for (unsigned axis = 0; axis < 3; ++axis) {
        unsigned d = widths[axis];
        for (unsigned j = 0; j < d; j+=2) {
            float a = p[axis]/std::pow(256., double(j)/d);
            float c = std::cos(a), s = std::sin(a);
            for (size_t k = offset+j; k < row.size(); k+=128) {
                float x = row[k], y = row[k+1];
                row[k] = x*c-y*s;
                row[k+1] = x*s+y*c;
            }
        }
        offset += d;
    }
}

using Matrix = std::vector<Vector>;
// CPU oracle on already projected, Q/K-normalized rows. Full bidirectional
// attention; the scalar path retains one row of scores at a time.
inline Matrix attention(Matrix q, Matrix k, const Matrix &v, const std::vector<Position> &pos) {
    size_t n = pos.size();
    if (!n || n>4608 || q.size()!=n || k.size()!=n || v.size()!=n)
        throw std::invalid_argument("Z attention length");
    size_t width = q.front().size();
    for (size_t i=0; i<n; ++i) {
        for (const Vector *row : std::array<const Vector*,3>{&q[i],&k[i],&v[i]})
            if (row->size()!=width || !std::all_of(row->begin(),row->end(),[](float x){return std::isfinite(x);}))
                throw std::invalid_argument("Z attention input");
        rotate(q[i],pos[i]);
        rotate(k[i],pos[i]);
    }
    Matrix out(n,Vector(width));
#if defined(G9_Z_BLAS) && !defined(G9_Z_TEST_GEMM)
    // Repack one head at a time. Each temporary tile holds at most 64 queries.
    const int m=static_cast<int>(n), d=128;
    const float one=1, zero=0, scale=1/std::sqrt(128.f);
    Vector query(n*d), key(n*d), value(n*d), scores(64*n), result(64*d);
    for (size_t h=0; h<width; h+=d) {
        for (size_t i=0;i<n;++i) {
            std::copy_n(q[i].begin()+h,d,query.begin()+i*d);
            std::copy_n(k[i].begin()+h,d,key.begin()+i*d);
            std::copy_n(v[i].begin()+h,d,value.begin()+i*d);
        }
        for (int i=0;i<m;i+=64) {
            const int count=std::min(64,m-i);
            sgemm_("T","N",&m,&count,&d,&scale,key.data(),&d,query.data()+i*d,&d,
                   &zero,scores.data(),&m);
            for (int j=0;j<count;++j) {
                float *row=scores.data()+j*m;
                float peak=*std::max_element(row,row+m);
                double sum=0;
                for (int r=0;r<m;++r) sum+=(row[r]=std::exp(row[r]-peak));
                if (!std::isfinite(sum)) throw std::overflow_error("Z attention softmax");
                for (int r=0;r<m;++r) row[r]/=sum;
            }
            sgemm_("N","N",&d,&count,&m,&one,value.data(),&d,scores.data(),&m,
                   &zero,result.data(),&d);
            for (int j=0;j<count;++j)
                std::copy_n(result.begin()+j*d,d,out[i+j].begin()+h);
        }
    }
#else
    std::vector<double> scores(n);
    for (size_t i=0; i<n; ++i) for (size_t h=0; h<width; h+=128) {
        for (size_t j=0; j<n; ++j) {
            double dot = 0;
            for (size_t d=h; d<h+128; ++d) dot += double(q[i][d])*k[j][d];
            scores[j] = dot/std::sqrt(128.);
        }
        double peak = *std::max_element(scores.begin(),scores.end()), sum = 0;
        for (auto &s : scores) sum += (s=std::exp(s-peak));
        if (!std::isfinite(sum)) throw std::overflow_error("Z attention softmax");
        for (size_t d=h; d<h+128; ++d) {
            double value = 0;
            for (size_t j=0; j<n; ++j) value += scores[j]*v[j][d];
            out[i][d] = value/sum;
        }
    }
#endif
    return out;
}
} // namespace g9image::z
