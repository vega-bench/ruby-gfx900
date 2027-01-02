#include "weights.h"
#include <chrono>
#include <cstdio>
#include <unistd.h>
using namespace g9image;

template<class F> void rejects(F f) {
    try { f(); } catch (const std::runtime_error &) { return; }
    throw std::runtime_error("invalid weight accepted");
}

int main(int argc, char **) {
    char path[] = "/tmp/g9-slice-XXXXXX";
    int fd = mkstemp(path);
    require(fd >= 0, "temporary weight fixture");
    close(fd);
    struct Cleanup { char *name; ~Cleanup(){std::remove(name);} } cleanup{path};
    // Deliberately unaligned payload with negative zero, 1.5, -2, infinity and NaN.
    unsigned char data[] = {42, 0,0,0,128, 0,0,192,63, 0,0,0,192, 0,0,128,127,
                            1,0,192,127, 0,60, 128,63, 0,124, 128,127};
    std::ofstream(path,std::ios::binary).write(reinterpret_cast<char*>(data),sizeof(data));
    Tensor t{path,"F32",{5},1,20,4};
    require(std::signbit(t.read(0,1)[0]),"signed zero");
    require(t.read(1,2)==Floats{1.5f,-2.f},"slice");
    require(t.read(5,0).empty(),"empty end slice");
    rejects([&]{t.read(2,2);});
    rejects([&]{t.read(4,1);});
    rejects([&]{t.read(5,1);});
    rejects([&]{t.read(UINT64_MAX,1);});
    t.bytes = 1u<<25;
    rejects([&]{t.read(0,(1u<<22)+1);});
    rejects([&]{t.read(7,1);});
    t = Tensor{path,"F16",{1},21,2,2};
    require(t.read(0,1)[0]==1,"F16");
    t.offset = 25;
    rejects([&]{t.read(0,1);});
    t = Tensor{path,"BF16",{1},23,2,2};
    require(t.read(0,1)[0]==1,"BF16");
    t.offset = 27;
    rejects([&]{t.read(0,1);});

    // Exercise every finite BF16 bit pattern, including signed zeros,
    // subnormals and the largest magnitudes, without using float arithmetic.
    {
        std::vector<uint32_t> expected;
        std::ofstream stream(path,std::ios::binary);
        stream.put(0);
        for (uint32_t value=0;value<65536;++value) {
            if ((value & 0x7f80)==0x7f80) continue;
            expected.push_back(value<<16);
            stream.put(char(value&255));
            stream.put(char(value>>8));
        }
        stream.close();
        t=Tensor{path,"BF16",{expected.size()},1,expected.size()*2,2};
        auto actual=t.read(0,expected.size());
        require(std::memcmp(actual.data(),expected.data(),expected.size()*4)==0,"BF16 finite bits");
        require(t.read(expected.size(),0).empty(),"empty BF16 slice");
        t.offset+=2;
        rejects([&]{ t.read(0,expected.size()); });
    }

    t = Tensor{path,"I64",{},0,8,8};
    rejects([&]{t.read(0,1);});
    if (argc>1) {
        constexpr size_t n = 1u<<22;
        Floats x(n, .625f);
        std::ofstream(path,std::ios::binary).write(reinterpret_cast<char*>(x.data()),n*4);
        t = Tensor{path,"F32",{n},0,n*4,4};
        require(t.read(0,n)==x,"full panel");
        auto start = std::chrono::steady_clock::now();
        for (size_t i=0; i<8; ++i) require(t.read(0,n)[i]==.625f,"repeat panel");
        std::chrono::duration<double> elapsed = std::chrono::steady_clock::now()-start;
        std::printf("8 x 16 MiB elapsed %.4f s\n", elapsed.count());
    }
}
