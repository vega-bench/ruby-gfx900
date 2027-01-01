#pragma once
#include "weights.h"
#include "unicode.h"
#include <array>
#include <filesystem>
#include <limits>
#include <unordered_map>

namespace g9image {

// Only the pinned Z-Image Turbo single-user Qwen2Tokenizer template.
// The caller verifies the immutable model archive before loading it.
class ZTokenizer {
    static constexpr uint32_t base_size=151643;
    static constexpr size_t context=512;
    struct Merge { uint32_t rank, id; };
    using Ids=std::vector<uint32_t>;
    std::array<uint32_t,256> bytes{};
    std::unordered_map<uint64_t,Merge> merges;
    std::map<std::string,uint32_t> added;

    static uint64_t key(uint32_t left, uint32_t right) {
        return (uint64_t(left)<<32)|right;
    }

    static std::ifstream open(const std::filesystem::path &path, size_t limit) {
        std::ifstream file(path,std::ios::binary|std::ios::ate);
        auto size=file.tellg();
        require(size>0 && uint64_t(size)<=limit,"missing or oversized tokenizer file");
        file.seekg(0);
        return file;
    }

    static std::string normalize(const std::string &prompt) {
        require(prompt.size()<=4096 && prompt.find_first_not_of(" \t\r\n")!=std::string::npos &&
                prompt.find('\0')==std::string::npos,"invalid Z prompt");
        std::vector<uint32_t> points;
        for (size_t offset=0;offset<prompt.size();) {
            uint32_t c=unicode_cpt_from_utf8(prompt,offset);
            require(c<0xd800 || c>0xdfff,"invalid Unicode scalar");
            points.push_back(c);
            require(points.size()<=1024,"prompt too long");
        }
        std::string result;
        for (auto c:unicode_cpts_normalize_nfc(points)) result+=unicode_cpt_to_utf8(c);
        return result;
    }

    // At each rank merge every non-overlapping occurrence, from the left.
    void word(const std::string &text, Ids &ids) const {
        Ids symbols;
        for (unsigned char byte:text) symbols.push_back(bytes[byte]);
        while (symbols.size()>1) {
            Merge best{std::numeric_limits<uint32_t>::max(),0};
            uint64_t pair=0;
            for (size_t i=1;i<symbols.size();++i) {
                auto k=key(symbols[i-1],symbols[i]);
                auto it=merges.find(k);
                if (it!=merges.end() && it->second.rank<best.rank) {
                    best=it->second;
                    pair=k;
                }
            }
            if (best.rank==std::numeric_limits<uint32_t>::max()) break;
            size_t out=0;
            for (size_t i=0;i<symbols.size();) {
                if (i+1<symbols.size() && key(symbols[i],symbols[i+1])==pair) {
                    symbols[out++]=best.id;
                    i+=2;
                } else {
                    symbols[out++]=symbols[i++];
                }
            }
            symbols.resize(out);
        }
        require(ids.size()+symbols.size()<=context,"Z prompt exceeds token budget");
        ids.insert(ids.end(),symbols.begin(),symbols.end());
    }

    void ordinary(const std::string &text, Ids &ids) const {
        // This spelling selects llama.cpp's dedicated Qwen2 pre-tokenizer.
        static const std::vector<std::string> pattern{
            R"((?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)"
        };
        if (!text.empty())
            for (auto &part:unicode_regex_split(text,pattern,false)) word(part,ids);
    }

public:
    explicit ZTokenizer(const std::filesystem::path &directory) {
        auto config=Json::parse(open(directory/"tokenizer_config.json",65536));
        require(config.at("tokenizer_class")=="Qwen2Tokenizer" &&
                config.at("pad_token")=="<|endoftext|>" && config.at("eos_token")=="<|im_end|>" &&
                config.at("add_prefix_space")==false && config.at("split_special_tokens")==false &&
                config.value("padding_side","right")=="right","unsupported Z tokenizer");
        const auto &special=config.at("added_tokens_decoder");
        require(special.is_object() && special.size()==26,"Z added token count");
        for (uint32_t id=base_size;id<base_size+special.size();++id) {
            auto &item=special.at(std::to_string(id));
            auto content=item.at("content").get<std::string>();
            require(!content.empty() && content.front()=='<' && content.back()=='>' &&
                    item.at("lstrip")==false && item.at("rstrip")==false &&
                    item.at("single_word")==false && added.emplace(content,id).second,
                    "unsupported Z added token");
        }
        require(added.at("<|endoftext|>")==base_size && added.at("<|im_start|>")==base_size+1 &&
                added.at("<|im_end|>")==base_size+2,"Z framing tokens");
        auto vocab=Json::parse(open(directory/"vocab.json",4u<<20));
        require(vocab.is_object() && vocab.size()==base_size,"Z vocabulary size");
        std::vector<bool> used(base_size);
        for (auto &item:vocab.items()) {
            auto id=number(item.value());
            require(id<base_size && !used[id] && !item.key().empty(),"invalid Z vocabulary");
            used[id]=true;
        }
        auto lookup=[&](const std::string &piece) {
            return vocab.at(piece).get<uint32_t>();
        };
        for (size_t i=0;i<bytes.size();++i) bytes[i]=lookup(unicode_byte_to_utf8(uint8_t(i)));
        auto file=open(directory/"merges.txt",3u<<20);
        std::string line;
        require(std::getline(file,line) && line=="#version: 0.2","Z merge format");
        merges.reserve(base_size-bytes.size());
        while (std::getline(file,line)) {
            auto split=line.find(' ');
            require(split!=std::string::npos && split>0 && split+1<line.size() &&
                    line.find(' ',split+1)==std::string::npos,"invalid Z merge");
            auto left=line.substr(0,split),right=line.substr(split+1);
            auto k=key(lookup(left),lookup(right));
            Merge merge{uint32_t(merges.size()),lookup(left+right)};
            require(merges.emplace(k,merge).second,"duplicate Z merge");
        }
        require(file.eof() && merges.size()+bytes.size()==base_size,"incomplete Z merges");
    }

    Ids active_ids(const std::string &prompt) const {
        // Frame before pre-tokenizing so leading whitespace and newlines
        // can combine with the template exactly as in the reference.
        std::string text="<|im_start|>user\n"+normalize(prompt)+"<|im_end|>\n<|im_start|>assistant\n";
        Ids ids;
        size_t begin=0;
        for (size_t at=0;at<text.size();++at) {
            if (text[at]!='<') continue;
            for (auto &[token,id]:added) {
                if (text.compare(at,token.size(),token)!=0) continue;
                ordinary(text.substr(begin,at-begin),ids);
                require(ids.size()<context,"Z prompt exceeds token budget");
                ids.push_back(id);
                begin=at+token.size();
                at=begin-1;
                break;
            }
        }
        ordinary(text.substr(begin),ids);
        return ids;
    }

    Json tokenize(const std::string &prompt) const {
        Ids ids=active_ids(prompt);
        Ids mask(ids.size(),1);
        mask.resize(context,0);
        ids.resize(context,added.at("<|endoftext|>"));
        return Json{{"input_ids",ids},{"attention_mask",mask}};
    }
};
} // namespace g9image
