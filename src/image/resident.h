#pragma once
#include "weights.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <memory>

namespace g9image {
// CPU-only mapping owned independently of worker lifetimes. A snapshot of
// page residency is not a lease. Recheck before and after each warm run.
class Mapping {
    void *ptr=MAP_FAILED;
    size_t bytes=0;
    size_t page=0;
public:
    Mapping(const std::string &file,size_t budget) {
        long n=sysconf(_SC_PAGESIZE);
        require(n>0,"page size");
        page=size_t(n);
        int fd=open(file.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
        require(fd>=0,"weight open");
        struct stat st{};
        if (fstat(fd,&st)==0 && S_ISREG(st.st_mode) && st.st_size>0 &&
            uint64_t(st.st_size)<=budget) {
            bytes=size_t(st.st_size);
            ptr=mmap(nullptr,bytes,PROT_READ,MAP_SHARED,fd,0);
        }
        close(fd);
        require(ptr!=MAP_FAILED,"weight map or RAM budget");
    }
    Mapping(const Mapping &)=delete;
    Mapping &operator=(const Mapping &)=delete;
    ~Mapping(){munmap(ptr,bytes);}
    size_t size() const {return bytes;}
    const unsigned char *slice(size_t offset,size_t count) const {
        require(offset<=bytes && count<=bytes-offset,"mapped range");
        return static_cast<const unsigned char *>(ptr)+offset;
    }
    void warm() const {
        auto p=static_cast<const volatile unsigned char *>(ptr);
        for (size_t i=0;i<bytes;i+=page) (void)p[i];
    }
    size_t resident() const {
#ifdef __APPLE__
        std::vector<char> flags((bytes-1)/page+1);
#else
        std::vector<unsigned char> flags((bytes-1)/page+1);
#endif
        require(mincore(ptr,bytes,flags.data())==0,"residency check");
        size_t total=0;
        for (size_t i=0;i<flags.size();++i)
            if (flags[i]&1) total+=std::min(page,bytes-i*page);
        return total;
    }
};

inline Weights indexed(const std::string &index) {
    std::ifstream input(index);
    require(bool(input),"cannot open index");
    auto j=Json::parse(input);
    const auto &map=j.at("weight_map");
    require(map.is_object() && !map.empty(),"empty shard index");
    std::set<std::string> shards;
    for (const auto &entry:map) {
        auto file=entry.get<std::string>();
        require(!file.empty() && file.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")==std::string::npos &&
                file.size()>12 && file.substr(file.size()-12)==".safetensors","bad shard path");
        shards.insert(file);
    }
    auto root=index.substr(0,index.rfind('/')+1);
    Weights result;
    for (const auto &file:shards) {
        auto w=inspect(root+file);
        for (const auto &[name,t]:w) require(map.at(name)==file,"wrong shard");
        merge(result,std::move(w));
    }
    require(result.size()==map.size(),"missing indexed weights");
    return result;
}
} // namespace g9image
