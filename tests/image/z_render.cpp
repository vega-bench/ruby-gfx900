// Offline, batch-one Z-Image Turbo trace. No reference tensors are input.
#include "reference.h"
#include "resident.h"
#include "encoder_output.h"
#ifdef G9_Z_PINNED
#include "z_pinned.h"
#endif
#include "z_tokenizer.h"
#include "z_transformer.h"
#include "z_noise.h"
#include "vae.h"
#include <chrono>
#include <charconv>
#include <iostream>
#include <sys/stat.h>

using namespace g9image;
namespace fs=std::filesystem;

static void write_file(const fs::path &path, const std::string &bytes) {
    std::ofstream f(path,std::ios::binary);
    f.write(bytes.data(),bytes.size());
    f.close();
    require(bool(f),"output write failed");
}

static void tensor(const fs::path &dir, const std::string &name, const Shape &shape, const Floats &data) {
    size_t count=1;
    for (auto d:shape) count*=d;
    require(count==data.size(),"output shape");
    for (float x:data) require(std::isfinite(x),"invalid trace");
    uint64_t bytes=count*sizeof(float);
    Json desc={{"dtype","F32"},{"shape",shape},{"data_offsets",{0,bytes}}};
    std::string header=Json{{"value",desc}}.dump();
    while (header.size()%8) header+=' ';
    uint64_t n=header.size();
    std::ofstream f(dir/(name+".safetensors"),std::ios::binary);
    f.write(reinterpret_cast<const char*>(&n),8);
    f.write(header.data(),n);
    f.write(reinterpret_cast<const char*>(data.data()),bytes);
    f.close();
    require(bool(f),"trace write failed");
}

static int render(int argc,char **argv,std::istream &input,z::Transformer::Joint joint,
                  void (*finish)()) {
    require(argc==4,"usage: z_render MODEL SEED NEW_OUTPUT < prompt");
    uint16_t endian=1;
    require(*reinterpret_cast<unsigned char*>(&endian)==1 && sizeof(float)==4,"host layout");
    uint32_t seed=0;
    const char *end=argv[2]+std::strlen(argv[2]);
    auto parsed=std::from_chars(argv[2],end,seed);
    require(parsed.ec==std::errc{} && parsed.ptr==end,"invalid seed");
    std::array<char,4097> buffer{};
    input.read(buffer.data(),buffer.size());
    require(input.eof() && !input.bad(),"prompt size");
    const std::string prompt(buffer.data(),size_t(input.gcount()));
    fs::path root(argv[1]), out(argv[3]);
    require(::mkdir(out.c_str(),0700)==0,"new private output directory required");
    auto start=std::chrono::steady_clock::now();
    auto progress=[&](const std::string &name) {
        auto seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        std::cout<<name<<" "<<seconds<<" s"<<std::endl;
    };
    auto tokens=ZTokenizer(root/"tokenizer").tokenize(prompt);
    write_file(out/"tokens.json",tokens.dump());
    auto ids=tokens.at("input_ids").get<std::vector<uint32_t>>();
    const auto &mask=tokens.at("attention_mask");
    ids.resize(std::count(mask.begin(),mask.end(),1));
    auto encoder=indexed((root/"text_encoder/model.safetensors.index.json").string());
#ifdef G9_Z_PINNED
    auto caption=z_pinned(encoder,ids);
#else
    auto caption=Encoder{encoder}.encode(Model::ZTurbo,ids,std::vector<bool>(ids.size(),true));
#endif
    {
        std::ofstream f(out/"conditioning.safetensors",std::ios::binary);
        write_conditioning(f,caption,Model::ZTurbo);
        f.close();
        require(bool(f),"conditioning write failed");
    }
    progress("encoded");
    auto weights=indexed((root/"transformer/diffusion_pytorch_model.safetensors.index.json").string());
    z::Transformer model{weights};
    model.joint=joint;
    auto latent=z_initial_noise(seed);
    const Shape image={16,1,64,64};
    tensor(out,"initial",image,latent);
    auto steps=schedule(Model::ZTurbo,512,ScheduleMode::ReferenceTrace);
    Json meta={{"seed",seed},{"family","z"},{"size",512},{"forwards",steps.size()}};
    for (size_t i=0;i<steps.size();++i) {
        auto step=steps[i];
        z::Matrix first;
        auto prediction=model.predict(latent,64,caption,step.time,i==0?&first:nullptr);
        if (!i) {
            Floats flat;
            flat.reserve(first.size()*model.width);
            for (const auto &row:first) flat.insert(flat.end(),row.begin(),row.end());
            tensor(out,"first-block",{1,first.size(),model.width},flat);
        }
        auto suffix=std::to_string(i);
        tensor(out,"prediction-0"+suffix,image,prediction);
        euler(latent,prediction,step);
        tensor(out,"latent-0"+suffix,{1,16,64,64},latent);
        meta["sigmas"].push_back(step.sigma);
        meta["timesteps"].push_back(1000.f*step.sigma);
        progress("forward "+suffix);
    }
    finish();
    meta["sigmas"].push_back(0);
    auto decoder=inspect((root/"vae/diffusion_pytorch_model.safetensors").string());
    auto sample=decode_input(Model::ZTurbo,patches(Model::ZTurbo,latent,64),64);
    auto rgb=ZDecoder(decoder).decode(sample,64);
    write_file(out/"native.png",png(rgb,512,512));
    for (auto &v:rgb) v=std::clamp(v*.5f+.5f,0.f,1.f);
    tensor(out,"pixels",{1,3,512,512},rgb);
    write_file(out/"complete.json",meta.dump(2));
    progress("complete");
    return 0;
}
#ifdef G9_Z_HYBRID
#include "z_hip_runner.h"
#else
int main(int argc,char **argv) try {
    return render(argc,argv,std::cin,z::block,[]{});
} catch (const std::exception &) {
    std::cerr<<"Z render failed. Check arguments, weights and output directory. Incomplete traces are invalid.\n";
    return 1;
}
#endif
