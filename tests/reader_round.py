"""Exercise the server scheduler without GPU timing noise. Run through buildq."""
import os, subprocess, tempfile
from pathlib import Path
src=(Path(__file__).resolve().parents[1]/"tools/g9-server.cpp").read_text()
start=src.index("    enum Round { PLAIN")
end=src.index("    // one round:",start)
code=r'''
#include <vector>
#include <string>
#include <cstdlib>
#include <cstdio>
#include <algorithm>
struct Fixture {
    struct Slot { int mt_n[2]{}; double mt_ms[2]{},mt_tok[2]{}; } S_[8];
    struct { struct { bool qwen4=true; } qwen; } mc_;
    bool reader_batch_logged_=false; bool sched_=true; int rd_slot_=7; unsigned rounds_=0;
    std::vector<double> pl_ms_[2] = {std::vector<double>(9,10),std::vector<double>(9,10)};
    std::vector<int> pl_n_[2] = {std::vector<int>(9,5),std::vector<int>(9,5)};
    double pr_tok_[2]{},pr_ms_[2]{}; int pr_n_[2]{};
    bool can_pair(const std::vector<int>&, const std::vector<int>&) {return false;}
''' + src[start:end] + r'''
};
int main(){
    Fixture f;
    std::vector<int> writers{0,1,2,3,4,5,6};
    auto pick=[&]{return f.next_round(writers,writers);};
    if (getenv("G9_ROUND")) return pick()!=Fixture::TURNS;
    if (pick()!=Fixture::PLAIN) {puts("FAIL: seven cold writers serialized beside prompt read");return 1;}
    f.rd_slot_=-1; if(pick()!=Fixture::TURNS) return 2;
    f.rd_slot_=7; f.mc_.qwen.qwen4=false; if(pick()!=Fixture::TURNS) return 3;
    f.mc_.qwen.qwen4=true;
    writers.resize(4);if(pick()!=Fixture::PLAIN) return 4;
    writers.resize(3);if(pick()!=Fixture::TURNS) return 5;
    writers.resize(1);if(pick()!=Fixture::TURNS) return 6;
    puts("PASS: crowded reader, idle, other model, boundary and solo");
}
'''
with tempfile.TemporaryDirectory() as d:
    exe=Path(d)/'policy'
    subprocess.run(['c++','-std=c++17','-x','c++','-','-o',exe],input=code,text=True,check=True)
    for force in ['', 'turns']:
        env=dict(os.environ)
        env.pop('G9_ROUND',None)
        if force:env['G9_ROUND']=force
        subprocess.run([exe],check=True,env=env)
