// Offline IPC and allocation policy. No HIP library or device calls.
#include "z_hip_guard.h"
#include "z_hip_hybrid.h"
#include <sys/socket.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <cstdio>
using namespace g9image;
using namespace g9image::z::hybrid;

namespace {
template<class F> void rejects(F f) {
    try { f(); } catch (const std::exception &) { return; }
    throw std::runtime_error("negative test failed");
}

void monitor_test(bool timeout) {
    int ends[2],ready[2];
    require(pipe(ends)==0 && pipe(ready)==0,"test pipes");
    pid_t pid=fork();
    require(pid>=0,"fork");
    if (pid==0) {
        close(ends[1]);
        close(ready[0]);
        if (dup2(ends[0],0)!=0) std::_Exit(90);
        setenv("G9_Z_GUARD_FD","0",1);
        setenv("G9_Z_TIMEOUT_SEC",timeout?"1":"8",1);
        Guard guard;
        if (write(ready[1],"!",1)!=1) std::_Exit(91);
        sleep(3);
        std::_Exit(92);
    }
    close(ends[0]);
    close(ready[1]);
    char ok=0;
    require(write(ends[1],"Z",1)==1 && read(ready[0],&ok,1)==1 && ok=='!',"admission");
    if (!timeout) close(ends[1]);
    int status=0;
    require(waitpid(pid,&status,0)==pid && WIFEXITED(status) && WEXITSTATUS(status)==125,"stop");
    if (timeout) close(ends[1]);
    close(ready[0]);
}
} // namespace

int main() {
    require(workspace_bytes(1056)==924563456 && workspace_bytes(1536)<(1ULL<<30),"capacity");
    for (unsigned device=0; device<2; ++device) {
        auto required=resident_bytes(1536,device);
        require(required==workspace_bytes(1536)+(device ? 16 : 12)*layer_bytes,"resident estimate");
        check_capacity(required+reserve_bytes,required);
        rejects([&]{ check_capacity(required+reserve_bytes-1,required); });
        rejects([&]{ check_capacity(0,required); });
    }
    rejects([]{ resident_bytes(1056,2); });
    rejects([]{ workspace_bytes(1055); });
    rejects([]{ workspace_bytes(1568); });
    for (int i=0; i<30; ++i)
        require(rank("layers."+std::to_string(i))==unsigned(i>=13),"device split");
    rejects([]{ rank("layers.30"); });
    rejects([]{ rank("layers.01"); });
    unsetenv("G9_Z_GUARD_FD");
    rejects([]{ Guard guard; });
    int nullfd=open("/dev/null",O_RDONLY);
    setenv("G9_Z_GUARD_FD",std::to_string(nullfd).c_str(),1);
    setenv("G9_Z_TIMEOUT_SEC","20",1);
    rejects([]{ Guard guard; });
    close(nullfd);
    int ends[2];
    require(socketpair(AF_UNIX,SOCK_STREAM,0,ends)==0,"socketpair");
    setenv("G9_Z_GUARD_FD",std::to_string(ends[0]).c_str(),1);
    setenv("G9_Z_TIMEOUT_SEC","7201",1);
    rejects([]{ Guard guard; });
    setenv("G9_Z_TIMEOUT_SEC","10",1);
    require(write(ends[1],"X",1)==1,"invalid token");
    rejects([]{ Guard guard; });
    require(write(ends[1],"Z",1)==1,"token");
    { Guard guard; guard.verify(); }
    close(ends[1]);
    rejects([]{ Guard guard; });
    close(ends[0]);
    monitor_test(false);
    monitor_test(true);
    std::puts("guard and partition passed");
}
