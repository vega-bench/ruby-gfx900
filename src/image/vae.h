#pragma once
#include "weights.h"
#include <algorithm>
#include <array>
#include <thread>
#include <exception>
#include <cstdlib>

#ifdef G9IMAGE_VAE_SGEMM
// Standard LP64 BLAS. No ATen or Diffusers operations in the native path.
extern "C" void sgemm_(const char*, const char*, const int*, const int*, const int*,
                       const float*, const float*, const int*, const float*, const int*,
                       const float*, float*, const int*);
#endif
namespace g9image {
// Offline FP32 oracle for the Z-Image Turbo AutoencoderKL decoder.
// Planar CHW, batch one. Input is already unscaled by decode_input().
// Use scalar convolution by default, or compile with G9IMAGE_VAE_SGEMM.
class ZDecoder {
    using Values = std::vector<float>;
    const Weights &weights;
    std::array<size_t,4> widths;
    size_t groups;
    static bool fast_enabled() {
        const char *flag=std::getenv("G9_Z_FAST_DECODE");
        if (!flag || std::strcmp(flag,"0")==0) return false;
        require(std::strcmp(flag,"1")==0,"VAE setting");
        return true;
    }
    const bool fast=fast_enabled();

    // At most two threads. Split only independent rows/groups, never the
    // floating-point reduction dimension. No concurrent BLAS calls.
    template<class F> static void halves(size_t count,F job) {
        std::exception_ptr failed;
        std::thread worker([&]{
            try { job(0,count/2); } catch (...) { failed=std::current_exception(); }
        });
        try { job(count/2,count); }
        catch (...) { worker.join(); throw; }
        worker.join();
        if (failed) std::rethrow_exception(failed);
    }

    Values read(const std::string &key, const Shape &shape) const {
        const auto &tensor = weights.at("decoder." + key);
        require(tensor.shape == shape, "VAE shape " + key);
        size_t count = 1;
        for (auto d : shape) count *= d;
        return tensor.read(0, count);
    }

    // OIHW correlation with zero padding. Linear attention projections
    // are the same operation with a two-dimensional weight matrix.
    Values conv(const Values &x, size_t side, size_t out, const std::string &name,
                size_t kernel = 3, bool linear = false) const {
        const size_t plane = side * side, in = x.size() / plane;
        Shape dims{out, in};
        if (!linear) dims.insert(dims.end(), {kernel, kernel});
        const auto w = read(name + ".weight", dims);
        const auto bias = read(name + ".bias", {out});
        Values result(plane * out);
#ifdef G9IMAGE_VAE_SGEMM
        // Expand only whole rows of patches, up to 2048 pixels (36 MiB max).
        // Column-major patches(pixels, channels*k*k) times weights(depth, out)
        // writes directly to the corresponding span of each CHW output channel.
        const int width = int(side), depth = int(in*kernel*kernel);
        const int stride = int(plane), outputs = int(out);
        const int rows = std::min(width, 2048 / width);
        Values patches(rows * width * depth);
        const float one = 1, zero = 0;
        for (int start = 0; start < width; start += rows) {
            int count = std::min(rows, width-start), pixels = count * width;
            for (int feature = 0; feature < depth; ++feature) {
                const int k = int(kernel);
                const int dx = feature % k - k/2, dy = feature/k % k - k/2;
                const int left = std::max(0,-dx), right = width - std::max(0,dx);
                const float *src = x.data() + (feature / (k*k)) * stride;
                for (int y = 0; y < count; ++y) {
                    float *dst = patches.data() + feature*pixels + y*width;
                    const int iy = start+y+dy;
                    if (iy < 0 || iy >= width || right <= left) {
                        std::fill_n(dst, width, 0.f);
                    } else {
                        if (left) dst[0] = 0;
                        if (right < width) dst[width-1] = 0;
                        std::copy_n(src + iy*width + left + dx, right-left, dst+left);
                    }
                }
            }
            sgemm_("N","N",&pixels,&outputs,&depth,&one,patches.data(),&pixels,
                   w.data(),&depth,&zero,result.data()+start*width,&stride);
        }
        if (fast) {
            for (size_t i=0; i<out; ++i)
                for (size_t j=0; j<plane; ++j) result[i*plane+j]+=bias[i];
        } else {
            for (size_t i = 0; i < result.size(); ++i) result[i] += bias[i / plane];
        }
#else
        for (size_t o = 0; o < out; ++o) {
            float *dst = result.data() + plane * o;
            std::fill_n(dst, plane, bias[o]);
            for (size_t c = 0; c < in; ++c) {
                const auto *src = x.data() + c * plane;
                for (size_t i = 0; i < kernel; ++i) {
                    for (size_t j = 0; j < kernel; ++j) {
                        float gain = w[((o * in + c) * kernel + i) * kernel + j];
                        const int dy = int(i) - int(kernel / 2), dx = int(j) - int(kernel / 2);
                        const int end = int(side);
                        for (int y = std::max(0,-dy); y < end - std::max(0,dy); ++y)
                            for (int t = std::max(0,-dx); t < end - std::max(0,dx); ++t)
                                dst[y * end + t] += gain * src[(y + dy) * end + t + dx];
                    }
                }
            }
        }
#endif
        return result;
    }

    Values norm(Values x, size_t side, const std::string &name, bool silu = true) const {
        const size_t plane = side * side, channels = x.size() / plane;
        const auto w = read(name + ".weight", {channels});
        const auto bias = read(name + ".bias", {channels});
        const size_t n = x.size() / groups;
        if (fast) {
            halves(groups,[&](size_t lo,size_t hi) {
                for (size_t group=lo; group<hi; ++group) {
                    const size_t start=group*n;
                    double mean=0, variance=0;
                    for (size_t i=start; i<start+n; ++i) mean+=x[i];
                    mean/=n;
                    for (size_t i=start; i<start+n; ++i)
                        variance+=(x[i]-mean)*(x[i]-mean);
                    double inv=1/std::sqrt(variance/n+1e-6);
                    for (size_t channel=start/plane; channel<(start+n)/plane; ++channel) {
                        float *p=x.data()+channel*plane;
                        for (size_t i=0; i<plane; ++i) {
                            float v=float((p[i]-mean)*inv*w[channel]+bias[channel]);
                            p[i]=silu ? v/(1.f+std::exp(-v)) : v;
                        }
                    }
                }
            });
            return x;
        }
        for (size_t start = 0; start < x.size(); start += n) {
            double mean = 0, variance = 0;
            for (size_t i = start; i < start+n; ++i) mean += x[i];
            mean /= n;
            for (size_t i = start; i < start+n; ++i)
                variance += (x[i]-mean) * (x[i]-mean);
            double inv = 1 / std::sqrt(variance / n + 1e-6);
            for (size_t i = start; i < start+n; ++i) {
                float v = float((x[i]-mean) * inv * w[i / plane] + bias[i / plane]);
                x[i] = silu ? v / (1.f + std::exp(-v)) : v;
            }
        }
        return x;
    }

    static void add(Values &x, const Values &y) {
        require(x.size() == y.size(), "VAE residual size");
        for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
    }

    Values residual(Values x, size_t side, size_t out, const std::string &name) const {
        auto y = conv(norm(x,side,name+".norm1"),side,out,name+".conv1");
        y = conv(norm(std::move(y),side,name+".norm2"),side,out,name+".conv2");
        if (x.size() != y.size()) x = conv(x,side,out,name+".conv_shortcut",1);
        add(y,x);
        return y;
    }

    // One noncausal head, a single row of attention scores at a time.
    Values attention(Values x, size_t side) const {
        const std::string key = "mid_block.attentions.0.";
        const size_t c = widths[0], n = side * side;
        auto z = norm(x,side,key+"group_norm",false);
        const auto q = conv(z,side,c,key+"to_q",1,true);
        const auto k = conv(z,side,c,key+"to_k",1,true);
        const auto v = conv(z,side,c,key+"to_v",1,true);
        Values scores(n);
        const float scale = 1.f / std::sqrt(float(c));
        if (fast) {
            // Traverse K and V in the reference order. Packing probabilities
            // along queries allows SIMD without reassociating any dot product.
            constexpr size_t width=16;
            halves((n+width-1)/width,[&](size_t lo,size_t hi) {
                Values packed(n*width), row(n);
                for (size_t t=lo; t<hi; ++t) {
                    const size_t start=t*width, active=std::min(width,n-start);
                    std::array<float,width> sums{};
                    for (size_t i=0; i<active; ++i) {
                        std::fill(row.begin(),row.end(),0.f);
                        for (size_t d=0; d<c; ++d) {
                            float u=q[d*n+start+i];
                            for (size_t j=0; j<n; ++j) row[j]+=u*k[d*n+j];
                        }
                        float peak=*std::max_element(row.begin(),row.end());
                        for (size_t j=0; j<n; ++j) {
                            float s=std::exp((row[j]-peak)*scale);
                            sums[i]+=s;
                            packed[j*width+i]=s;
                        }
                        require(sums[i]>0 && std::isfinite(sums[i]),"VAE attention overflow");
                    }
                    for (size_t d=0; d<c; ++d) {
                        std::array<float,width> acc{};
                        for (size_t j=0; j<n; ++j)
                            for (size_t i=0; i<width; ++i) acc[i]+=packed[j*width+i]*v[d*n+j];
                        for (size_t i=0; i<active; ++i) z[d*n+start+i]=acc[i]/sums[i];
                    }
                }
            });
            add(x,conv(z,side,c,key+"to_out.0",1,true));
            return x;
        }
        for (size_t i = 0; i < n; ++i) {
            std::fill(scores.begin(),scores.end(),0.f);
            for (size_t d = 0; d < c; ++d)
                for (size_t j = 0; j < n; ++j)
                    scores[j] += q[d*n+i] * k[d*n+j];
            float peak = *std::max_element(scores.begin(),scores.end()), sum = 0;
            for (float &s : scores) {
                s = std::exp((s-peak) * scale);
                sum += s;
            }
            require(sum > 0 && std::isfinite(sum), "VAE attention overflow");
            for (size_t d = 0; d < c; ++d) {
                float value = 0;
                for (size_t j = 0; j < n; ++j) value += scores[j] * v[d*n+j];
                z[d*n+i] = value / sum;
            }
        }
        add(x,conv(z,side,c,key+"to_out.0",1,true));
        return x;
    }

    Values upsample(const Values &x, size_t side) const {
        Values y(x.size()*4);
        if (fast) {
            for (size_t i=0; i<x.size(); i+=side) {
                auto dst=y.data()+4*i;
                for (size_t j=0; j<side; ++j) dst[2*j]=dst[2*j+1]=x[i+j];
                std::copy_n(dst,2*side,dst+2*side);
            }
            return y;
        }
        for (size_t i = 0; i < y.size(); ++i)
            y[i] = x[i / (4*side) * side + i % (2*side) / 2];
        return y;
    }

public:
    // Decoder order. Smaller dimensions are for synthetic tests only.
    explicit ZDecoder(const Weights &w, std::array<size_t,4> channels = {512,512,256,128},
                      size_t norm_groups = 32)
        : weights(w), widths(channels), groups(norm_groups) {
        for (auto c : widths)
            require(groups && c && c <= 512 && c % groups == 0, "VAE group layout");
    }

    // Raw decoder RGB output (before image postprocessing).
    Values decode(const Values &latent, size_t side) const {
        require(side && side <= 128 && latent.size() == 16*side*side, "VAE latent layout");
        for (float f : latent) require(std::isfinite(f), "VAE nonfinite latent");
        auto x = conv(latent,side,widths[0],"conv_in");
        x = residual(std::move(x),side,widths[0],"mid_block.resnets.0");
        x = attention(std::move(x),side);
        x = residual(std::move(x),side,widths[0],"mid_block.resnets.1");
        for (size_t block = 0; block < widths.size(); ++block) {
            const auto name = "up_blocks." + std::to_string(block);
            for (size_t i = 0; i < 3; ++i)
                x = residual(std::move(x),side,widths[block],name+".resnets."+std::to_string(i));
            if (block+1 < widths.size()) {
                x = upsample(x,side);
                side *= 2;
                x = conv(x,side,widths[block],name+".upsamplers.0.conv");
            }
        }
        x = conv(norm(std::move(x),side,"conv_norm_out"),side,3,"conv_out");
        for (float f : x) require(std::isfinite(f), "VAE nonfinite output");
        return x;
    }
};
} // namespace g9image
