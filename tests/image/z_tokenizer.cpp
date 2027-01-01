#include "z_tokenizer.h"
#include <iostream>

int main(int argc, char **argv) try {
    g9image::require(argc==2,"tokenizer directory required");
    std::array<char,4097> input{};
    std::cin.read(input.data(),input.size());
    g9image::require(std::cin.eof() && !std::cin.bad(),"invalid or oversized prompt");
    std::string prompt(input.data(),size_t(std::cin.gcount()));
    g9image::ZTokenizer tokenizer(argv[1]);
    std::cout<<tokenizer.tokenize(prompt)<<'\n';
    return 0;
} catch (const std::exception &) {
    std::cerr<<"Z tokenizer rejected the prompt or tokenizer files\n";
    return 1;
}
