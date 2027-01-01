#pragma once
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <poll.h>
#include <stdexcept>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace g9image::z::hybrid {
// A liveness signal from a trusted launcher, not authentication. Permissions,
// trusted paths, exclusive lease and independent fault policy stay external.
class Guard {
    using Clock=std::chrono::steady_clock;
    int channel;
    Clock::time_point deadline;
    std::atomic<bool> finished{false};
    std::thread monitor;

    static int number(const char *key,int low,int high) {
        const char *text=std::getenv(key);
        if (!text) throw std::runtime_error("missing guard environment");
        int value=0;
        const char *end=text+std::strlen(text);
        auto r=std::from_chars(text,end,value);
        if (r.ec!=std::errc{} || r.ptr!=end || value<low || value>high)
            throw std::runtime_error("guard setting");
        return value;
    }
    bool active(int ms) const {
        pollfd event{channel,POLLIN,0};
        return ::poll(&event,1,ms)==0 && Clock::now()<deadline;
    }
public:
    Guard() : channel(number("G9_Z_GUARD_FD",0,1048575)),
              deadline(Clock::now()+std::chrono::seconds(number("G9_Z_TIMEOUT_SEC",1,7200))) {
        struct stat st{};
        if (fstat(channel,&st)!=0 || !(S_ISFIFO(st.st_mode) || S_ISSOCK(st.st_mode)))
            throw std::runtime_error("guard channel type");
        pollfd event{channel,POLLIN,0};
        char token=0;
        auto left=std::chrono::duration_cast<std::chrono::milliseconds>(deadline-Clock::now()).count();
        if (left<=0 || ::poll(&event,1,left<10000 ? int(left) : 10000)!=1 ||
            event.revents!=POLLIN || read(channel,&token,1)!=1 || token!='Z' || !active(0))
            throw std::runtime_error("guard admission");
        monitor=std::thread([this]{
            while (!finished.load()) {
                if (!active(100)) std::_Exit(125);
            }
        });
    }
    int fd() const { return channel; }
    void verify() const {
        if (!active(0)) throw std::runtime_error("guard revoked");
    }
    ~Guard() {
        finished.store(true);
        monitor.join();
    }
};
} // namespace g9image::z::hybrid
