#include "z_noise.h"
#include <charconv>
#include <iostream>
#include <string_view>

// Binary FP32 output for the independent Python comparison.
int main(int argc, char **argv) {
    if (argc!=2) return 1;
    std::string_view text(argv[1]);
    uint32_t seed=0;
    const char *end=text.data()+text.size();
    auto parsed=std::from_chars(text.data(),end,seed);
    if (parsed.ec!=std::errc{} || parsed.ptr!=end) return 1;
    const auto noise=g9image::z_initial_noise(seed);
    std::cout.write(reinterpret_cast<const char *>(noise.data()),noise.size()*sizeof(float));
    return std::cout.flush() ? 0 : 1;
}
