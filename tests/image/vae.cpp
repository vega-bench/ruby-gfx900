// Build from the Ruby root with C++17 -Isrc/image -isystem third_party/llama.cpp/vendor.
#include "vae.h"
#include <iostream>
#include <cassert>

using namespace g9image;

template<class F> void reject(F f) {
    try { f(); }
    catch (const std::exception &) { return; }
    throw std::runtime_error("invalid VAE input accepted");
}

int main(int argc, char **argv) {
    Weights empty;
    reject([&] { ZDecoder decoder(empty,{8,8,8,4},0); });
    reject([&] { ZDecoder decoder(empty,{8,8,8,5},2); });
    ZDecoder invalid(empty);
    reject([&] { invalid.decode({},0); });
    reject([&] { invalid.decode({},129); });
    reject([&] { invalid.decode(std::vector<float>(63),2); });
    reject([&] { invalid.decode(std::vector<float>(64,NAN),2); });
    if (argc == 1) return 0;
    require(argc == 2,"expected one synthetic file");
    auto weights = inspect(argv[1]);
    ZDecoder decoder(weights,{16,16,8,4},2);
    auto latent = weights.at("latent").read(0,64);
    const auto expected = weights.at("expected").read(0,768);
    const auto rgb = decoder.decode(latent,2);
    require(rgb.size() == expected.size(),"VAE output shape");
    double peak = 0, sum = 0, reference = 0;
    for (size_t i = 0; i < rgb.size(); ++i) {
        double error = double(rgb[i])-expected[i];
        peak = std::max(peak,std::abs(error));
        sum += error*error;
        reference += double(expected[i])*expected[i];
    }
    std::cout << "max abs " << peak << " relative L2 " << std::sqrt(sum/reference) << '\n';
    require(peak < 1e-4 && sum < 1e-8 * reference,"VAE miniature mismatch");
    weights.at("decoder.conv_out.weight").shape = {3,4,1,1};
    reject([&] { decoder.decode(latent,2); });
    weights.erase("decoder.mid_block.attentions.0.to_v.bias");
    reject([&] { decoder.decode(latent,2); });
}
