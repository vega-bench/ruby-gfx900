// Compile instead of z_hip_block.hip for the supervised renderer. Only this
// translation unit requires HIP. The joint blocks use no peer mapping.
#include "z_hip_block.hip"
#include "z_hip_hybrid.h"
#include "z_hip_devices.h"
#include <cstdio>
namespace g9image::z::hybrid {
namespace {
struct Slot {
    float *base=nullptr;
    probe::Parameters weights;
};
bool resident=false, timing=false;
probe::Profile profile;
double joint_seconds=0;
unsigned forward=0;

struct Device {
    int id=-1;
    float *workspace=nullptr;
    size_t capacity=0, allocated=0;
    std::map<unsigned,Slot> layers;

    void headroom(size_t required) {
        size_t available=0,total=0;
        probe::check(hipMemGetInfo(&available,&total));
        check_capacity(available,required);
    }
    void prepare(size_t rows,unsigned device) {
        require(id>=0,"Z device identity");
        probe::check(hipSetDevice(id));
        size_t need=workspace_bytes(rows)-(resident ? layer_bytes : 0);
        if (!workspace) {
            headroom(resident ? resident_bytes(rows,device) : need);
            require(need<=(size_t(1)<<30),"Z arena budget");
            probe::check(hipMalloc(reinterpret_cast<void**>(&workspace),need));
            allocated=capacity=need;
        }
        require(capacity==need,"Z shape changed");
    }

    // A process serves exactly one immutable checkpoint and one render.
    const probe::Parameters *lookup(unsigned layer,const Weights &params,probe::Profile *stats) {
        if (!resident) return nullptr;
        auto &slot=layers[layer];
        if (!slot.base) {
            require(layers.size()<=(layer<13 ? 13u : 17u),"layer cache bound");
            headroom(layer_bytes);
            probe::check(hipMalloc(reinterpret_cast<void**>(&slot.base),layer_bytes));
            allocated+=layer_bytes;
            probe::Arena arena(slot.base,layer_bytes);
            slot.weights=probe::stage(arena,params,3840,stats);
            require(arena.bytes==layer_bytes,"Z cached bytes");
        }
        return &slot.weights;
    }
};
Device cards[2];
}

void identify() {
    const DeviceSelection selection(std::getenv("G9_Z_DEVICE_0"), std::getenv("G9_Z_DEVICE_1"));
    require(cards[0].id < 0 && cards[1].id < 0, "Z device selection already committed");
    resident=probe::flag("G9_Z_RESIDENT");
    timing=probe::flag("G9_Z_TIMING");
    int count=0;
    probe::check(hipGetDeviceCount(&count));
    selection.check_count(count);
    std::array<DeviceIdentity,2> visible;
    for (int i=0; i<count; ++i) {
        hipDeviceProp_t prop{};
        probe::check(hipGetDeviceProperties(&prop,i));
        char address[64]{};
        probe::check(hipDeviceGetPCIBusId(address,sizeof(address),i));
        visible[i]={address,prop.gcnArchName};
    }
    const auto ordinals = selection.resolve(visible);
    for (int rank=0; rank<2; ++rank) cards[rank].id=ordinals[rank];
    probe::check(hipSetDevice(cards[0].id));
}

void check_block_headroom() {
    require(cards[0].id >= 0, "Z block device not selected");
    cards[0].headroom(workspace_bytes(1056));
}

Matrix joint(const Weights &weights,const std::string &prefix,Matrix x,
             const std::vector<Position> &pos,const Vector &time) {
    auto start=probe::Profile::Clock::now();
    const auto layer=layer_index(prefix), device=rank(prefix);
    auto &card=cards[device];
    probe::Fixture f;
    f.params=parameters(weights,prefix);
    require(pos.size()==x.size() && time.size()==256,"Z joint input");
    f.pos=pos;
    f.time=time;
    f.hidden.reserve(3840*x.size());
    for (const auto &row : x) {
        require(row.size()==3840,"Z joint width");
        f.hidden.insert(f.hidden.end(),row.begin(),row.end());
    }
    card.prepare(x.size(),device);
    auto *stats=timing ? &profile : nullptr;
    auto *cached=card.lookup(layer,f.params,stats);
    size_t bytes=0;
    auto out=probe::evaluate(f,3840,bytes,card.workspace,card.capacity,cached,stats);
    require(bytes==card.capacity && out.size()==f.hidden.size(),"Z allocation plan");
    for (float v : out)
        if (!std::isfinite(v)) throw std::runtime_error("nonfinite Z joint output");
    for (size_t i=0; i<x.size(); ++i)
        std::copy_n(out.begin()+i*3840,3840,x[i].begin());
    if (timing) {
        joint_seconds+=std::chrono::duration<double>(probe::Profile::Clock::now()-start).count();
        if (layer==29) {
            profile.report(forward++,cards[0].allocated+cards[1].allocated,joint_seconds);
            joint_seconds=0;
            profile=probe::Profile{};
        }
    }
    return x;
}

void finish() {
    bool ok=true;
    for (auto &card : cards) {
        if (!card.workspace) continue;
        if (hipSetDevice(card.id)!=hipSuccess) { ok=false; continue; }
        for (auto &entry : card.layers)
            if (entry.second.base && hipFree(entry.second.base)!=hipSuccess) ok=false;
        card.layers.clear();
        if (hipFree(card.workspace)!=hipSuccess) ok=false;
        card.workspace=nullptr;
    }
    require(ok,"Z GPU release failed");
}
} // namespace g9image::z::hybrid
