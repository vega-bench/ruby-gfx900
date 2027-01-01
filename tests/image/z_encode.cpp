#include "encoder_output.h"
#ifdef G9_Z_PINNED
#include "z_pinned.h"
#endif
#include "resident.h"
#include "z_tokenizer.h"
#include <iostream>

using namespace g9image;
int main(int argc, char **argv) try {
    require(argc==2,"Z model directory required");
    std::array<char,4097> input{};
    std::cin.read(input.data(),input.size());
    require(std::cin.eof() && !std::cin.bad(),"invalid or oversized prompt");
    std::string prompt(input.data(),size_t(std::cin.gcount()));
    std::filesystem::path root(argv[1]);
    auto ids=ZTokenizer(root/"tokenizer").active_ids(prompt);
    // Only trailing padding is omitted. No active state can attend to that suffix.
    std::vector<bool> mask(ids.size(),true);
    auto weights=indexed((root/"text_encoder"/"model.safetensors.index.json").string());
#ifdef G9_Z_PINNED
    auto rows=z_pinned(weights,ids);
#else
    auto rows=Encoder{weights}.encode(Model::ZTurbo,ids,mask);
#endif
    write_conditioning(std::cout,rows,Model::ZTurbo);
    return 0;
} catch (const std::exception &) {
    std::cerr<<"Z encoding failed. Check prompt, model directory and output stream.\n";
    return 1;
}
