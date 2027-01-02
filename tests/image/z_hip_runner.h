// Included only by the hybrid build of z_render.cpp.
#include "z_hip_guard.h"
#include "z_hip_hybrid.h"

int main(int argc,char **argv) try {
    using namespace g9image::z;
    require(argc==5,"hybrid arguments");
    const std::string mode=argv[1];
    require(mode=="block" || mode=="render","hybrid mode");
    hybrid::Guard guard;
    if (mode=="block") {
        std::array<std::string,3> shards;
        for (size_t i=0; i<3; ++i) {
            auto name="diffusion_pytorch_model-0000"+std::to_string(i+1)+"-of-00003.safetensors";
            shards[i]=(fs::path(argv[2])/"transformer"/name).string();
        }
        guard.verify();
        hybrid::identify();
        hybrid::check_block_headroom();
        size_t bytes=0;
        auto e=probe::compare_first(argv[3],argv[4],shards,bytes);
        bool pass=probe::passes(e[0]) && probe::passes(e[1]) && bytes==hybrid::workspace_bytes(1056);
        guard.verify();
        Json result={{"cpu_l2",e[0].relative_l2},{"cpu_peak",e[0].relative_peak},
                     {"reference_l2",e[1].relative_l2},{"reference_peak",e[1].relative_peak},
                     {"bytes",bytes},{"pass",pass}};
        std::cout<<result.dump()<<std::endl;
        return pass ? 0 : 1;
    }
    std::ifstream file;
    std::istream *input=&std::cin;
    if (auto path=std::getenv("G9_Z_PROMPT_FILE")) {
        file.open(path,std::ios::binary);
        require(file.good(),"prompt unavailable");
        input=&file;
    } else {
        require(guard.fd()!=STDIN_FILENO,"prompt file required with stdin guard");
    }
    guard.verify();
    hybrid::identify();
    try {
        int result=render(argc-1,argv+1,*input,hybrid::joint,hybrid::finish);
        guard.verify();
        return result;
    } catch (...) {
        hybrid::finish();
        throw;
    }
} catch (const std::exception &) {
    std::cerr<<"Guarded Z run failed. Discard incomplete output and verify cleanup.\n";
    return 1;
}
