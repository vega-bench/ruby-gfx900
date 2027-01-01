// Synthetic identities only. No runtime or device access.
#include "z_hip_devices.h"
using namespace g9image::z::hybrid;

template<class F> static void reject(F run) {
    try { run(); }
    catch (const std::invalid_argument &) { return; }
    throw std::runtime_error("invalid device configuration accepted");
}

int main() {
    const char *a = "ABCD:0A:1F.7";
    const char *b = "1234:ff:00.0";
    reject([&] { DeviceSelection pair(nullptr,b); });
    reject([&] { DeviceSelection pair(a,nullptr); });
    reject([&] { DeviceSelection pair(a,"abcd:0a:1f.7"); });
    for (const char *bad : {"", "0", "1", "abcd:0a:00", "abcz:0a:00.0", "abcd:0a:20.0",
                            "abcd:0a:00.8", "abcd:0a:00.0 ", "abcd:0a:00:0", "abcd:0a:00.*",
                            "abcd:0a:00.0,1234:ff:00.0", "-bcd:0a:00.0"}) {
        reject([&] { DeviceSelection pair(bad,b); });
    }
    const DeviceSelection pair(a,b);
    pair.check_count(2);
    for (int count : {-1,0,1,3,8}) reject([&] { pair.check_count(count); });
    const DeviceIdentity first{"abcd:0a:1f.7","gfx900:xnack-"};
    const DeviceIdentity second{b,"gfx900"};
    if (pair.resolve({first,second}) != std::array<int,2>{0,1} ||
        pair.resolve({second,first}) != std::array<int,2>{1,0})
        throw std::runtime_error("incorrect assignment of visible GPU to rank");
    reject([&] { pair.resolve({first,first}); });
    reject([&] { pair.resolve({second,second}); });
    reject([&] { pair.resolve({first,DeviceIdentity{"1234:ff:01.0","gfx900"}}); });
    reject([&] { pair.resolve({DeviceIdentity{"","gfx900"},second}); });
    for (const char *arch : {"", "gfx9000", "gfx906", "gfx900-xnack"}) {
        reject([&] { pair.resolve({first,DeviceIdentity{b,arch}}); });
    }
}
