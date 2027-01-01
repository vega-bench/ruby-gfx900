// Weight-host-only CLI. Accept an already unscaled CPU sample in NCHW order.
#include "vae.h"
#include <iostream>

int main(int argc, char **argv) {
    using namespace g9image;
    try {
        require(argc == 3, "expected VAE weights and input sample");
        auto inputs = inspect(argv[2]);
        const auto &sample = inputs.at("latent");
        const auto &s = sample.shape;
        require(sample.dtype=="F32" && s.size()==4 && s[0]==1 && s[1]==16
                && s[2]==s[3] && s[2]>0 && s[2]<=64, "invalid decoder sample");
        auto weights = inspect(argv[1]);
        auto rgb = ZDecoder(weights).decode(sample.read(0,16*s[2]*s[2]),s[2]);
        std::cout.write(reinterpret_cast<const char *>(rgb.data()),rgb.size()*sizeof(float));
        require(bool(std::cout.flush()),"write failed");
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
