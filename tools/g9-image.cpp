#include "resident.h"
#include "encoder_output.h"
#include <iostream>

using namespace g9image;
int main(int argc, char **argv) try {
    const char *usage = "usage: g9-image inspect FILE... [--adapter FILE] | headers | "
                        "encode z|klein model.safetensors.index.json <tokens.json >conditioning.safetensors";
    require(argc >= 2, usage);
    if (std::string(argv[1]) == "--help") {
        std::cout << usage << '\n';
        return 0;
    }
    if (std::string(argv[1])=="encode") {
        require(argc==4,"encode z|klein model.safetensors.index.json <tokens.json >conditioning.safetensors");
        std::string family=argv[2];
        require(family=="z" || family=="klein","unknown encoder");
        auto tokens=Json::parse(std::cin);
        std::vector<uint32_t> ids;
        std::vector<bool> mask;
        require(tokens.at("input_ids").is_array() && tokens.at("attention_mask").is_array(),"token arrays");
        for (auto &v:tokens.at("input_ids")) {
            require(number(v)<=UINT32_MAX,"invalid token");
            ids.push_back(number(v));
        }
        for (auto &v:tokens.at("attention_mask")) {
            require(number(v)<=1,"invalid mask");
            mask.push_back(number(v)!=0);
        }
        auto weights=indexed(argv[3]);
        auto model=family=="z"?Model::ZTurbo:Model::Klein4;
        write_conditioning(std::cout,Encoder{weights}.encode(model,ids,mask),model);
        return 0;
    }
    Weights base, adapter;
    auto add = [&](Weights w, bool lora) {
        Json counts = Json::object();
        for (auto &[k,t] : w) counts[t.dtype] = counts.value(t.dtype,uint64_t(0)) + t.bytes;
        std::cout << Json{{"tensors",w.size()},{"bytes",counts},{"file",w.begin()->second.file}} << '\n';
        merge(lora ? adapter : base, std::move(w));
    };
    if (std::string(argv[1]) == "headers") {
        require(argc == 2, usage);
        // One transformer per stream. No payloads follow the binary headers.
        std::string line;
        while (std::getline(std::cin,line)) {
            auto m = Json::parse(line);
            add(header(std::cin, m.at("file"), number(m.at("size"))), m.at("adapter"));
        }
        require(std::cin.eof(), "header stream interrupted");
    } else {
        require(std::string(argv[1])=="inspect", usage);
        for (int i=2;i<argc;++i) {
            bool flag = std::string(argv[i])=="--adapter";
            if (flag) require(++i == argc-1, "one adapter must be last");
            std::string path=argv[i];
            bool index=path.size()>=11 && path.substr(path.size()-11)==".index.json";
            add(index ? indexed(path) : inspect(path),flag);
        }
    }
    require(!base.empty(),"missing base");
    if (!adapter.empty()) {
        auto pairs = bind_adapter(base,adapter);
        std::cout << Json{{"matched",pairs.size()}} << '\n';
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << "g9-image: " << e.what() << '\n';
    return 1;
}
