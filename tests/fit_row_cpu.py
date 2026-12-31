"""Compile the Qwen fit/admission functions with fake HIP memory and pre-sized tensors."""
from pathlib import Path
import argparse
import subprocess

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('out', type=Path)
parser.add_argument('--dry-run', action='store_true')
args = parser.parse_args()
core = root/'src/core'
src = (core/'fit.cpp').read_text()
# Keep fit_qwen_est, both split branches, FitPlan and fit_ctx verbatim.
src = src[src.index('namespace g9 {'):src.index('FitPlan fit_flint(')] + src[src.index('int fit_ctx('):src.index('void vram_limit_from_env(')]
src = src[:src.index('static size_t mat_bytes(')] + src[src.index('FitPlan fit_qwen('):]
shim = r"""
#include "fit.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
namespace g9 {
GGUFFile::~GGUFFile() = default;
void GGUFFile::open(const std::string &) { std::abort(); }
const TensorInfo *GGUFFile::find(const std::string &s) const {
    for (auto &t : tensors()) if (t.name==s) return &t;
    return nullptr;
}
static size_t mat_bytes(const TensorInfo &t) { return t.nbytes; }
static size_t q8_bytes(int64_t k) { return k/32*36; }
static int dev=0;
static size_t avail[2];
static void hipGetDevice(int *d) { *d=dev; }
static void hipSetDevice(int d) { dev=d; }
static void hipGetDeviceCount(int *n) { *n=2; }
static size_t device_free_bytes() { return avail[dev]; }
static size_t device_total_bytes() { return avail[dev]; }
#define G9_CK(x) x
}
"""
cases = r"""
}
using namespace g9;
int main() {
    for(auto k:{"G9_SPLIT","G9_TSPLIT","G9_RSPLIT","G9_KV_HOST","G9_FIT_QSA","G9_QSA_QG"}) unsetenv(k);
    QwenConfig c;
    c.qwen4=c.moe=true; c.n_layer=40; c.n_layer_all=41; c.n_embd=2048;
    c.n_head=16; c.n_head_kv=2; c.head_dim=256; c.n_ff=c.expert_ff=512;
    c.ssm_v_heads=32; c.ssm_k_heads=16; c.ssm_state=128; c.ssm_inner=4096; c.ssm_conv=4;
    c.n_expert=256; c.n_expert_used=8; c.idx_pool=4; c.idx_dim=128;
    for(int i=0;i<41;++i) c.role.push_back(i<40 && i%4!=3 ? LayerRole::Recurrent : LayerRole::Attention);
    GGUFFile f;
    auto &ts=const_cast<std::vector<TensorInfo>&>(f.tensors());
    TensorInfo t{}; t.name="blk.0.ffn_down_exps.weight"; t.nbytes=24000000000ULL; ts.push_back(t);
    t.name="blk.0.ffn_down_shexp.weight"; t.nbytes=1600000000; ts.push_back(t);
    int fail=0;
    auto check=[&](const char *name,bool ok){ printf("%s %s\n",ok?"PASS":"FAIL",name); fail+=!ok; };
    auto run=[&](int slots,int ctx,bool explicit_ctx=true,bool mtp=true,bool q8=true){
        try {return fit_qwen_ctx(f,c,mtp,q8,1,"",ctx,explicit_ctx,slots,"fixture");}
        catch (const std::runtime_error&) {return -1;}
    };
    const size_t big=34100000000ULL, small=16ULL<<30;
    avail[0]=avail[1]=big;
    auto single=fit_qwen_est(f,c,true,true,1,"",0,40,true);
    check("single full dimensions",single.per_token==15552 && single.per_slot==137625600 && run(6,262144)==-1);
    setenv("G9_SPLIT","0,1:20",1);
    check("layer split unchanged",run(1,65536)==65536 && run(6,262144)==-1);
    unsetenv("G9_SPLIT");
    setenv("G9_RSPLIT","0,1",1);
    check("issue79 six slots",run(6,262144)==262144);
    check("four slots",run(4,262144)==262144);
    check("MTP off",run(6,262144,true,false)==262144);
    check("f16 KV OOM",run(6,262144,true,true,false)==-1);
    check("real OOM",run(8,524288)==-1);
    avail[0]=avail[1]=small;
    check("16 GiB small context",run(4,8192)==8192);
    check("16 GiB excessive context",run(4,65536)==-1);
    avail[0]=big;
    check("peer OOM",run(4,65536)==-1);
    check("implicit clamp",run(4,65536,false)==35840);
    setenv("G9_RSPLIT","1,0",1);
    check("reversed peer OOM",run(4,65536)==-1 && dev==0);
    avail[1]=30000000000ULL;
    check("replicated QSA protects 30 GB",run(6,262144)==-1);
    avail[1]=big;
    check("rank state and QSA slope",run(6,524288,false)==316416);
    c.n_head_kv=1;
    check("odd KV refused",run(1,4096)==-1);
    c.n_head_kv=2;
    setenv("G9_RSPLIT","0,0",1);
    check("duplicate device refused",run(1,4096)==-1);
    return fail!=0;
}
"""
cmd = ['g++','-std=c++17','-ffunction-sections','-fdata-sections','-Wl,--gc-sections',
       '-I'+str(core),'-I'+str(root/'third_party/llama.cpp/ggml/include'),
       str(core/'config.cpp'),'-x','c++','-','-o',str(args.out)]
if args.dry_run:
    print(*cmd)
else:
    subprocess.run(cmd, input=shim+src+cases, text=True, check=True)
    raise SystemExit(subprocess.call([str(args.out.resolve())]))
