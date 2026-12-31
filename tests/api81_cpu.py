# The model-free checks of the API features (docs/api.md, Optional features): syntax of g9-server, g9-api-test, the small CPU
# programs, and compaction with OpenSSL. About 25 s through buildq. No GPU, no weights. It borrows compiler flags and libraries from
# a finished CMake build: G9_API81_LIBS=DIR/build. Output: build/api81. Arguments: syntax api small ossl (default all).
import os, re, shlex, subprocess as sp, sys
from pathlib import Path
R=Path(__file__).resolve().parents[1]; os.chdir(R)
T=Path(os.environ.get('G9_API81_LIBS','../scratch/do/trees/4664237dacb3/build')).resolve()
out=R/'build/api81'; out.mkdir(parents=True,exist_ok=True); q=[os.path.expanduser('~/LLMs/gfx906-tooling/buildq/buildq'),'-n','api81-combined','-p','5','--']
u=f'{os.getuid()}:{os.getgid()}'
def dock(cmd,wd='/opt/ruby'):
    return sp.run(q+['docker','run','--rm','--pull=never','--network=none','--user',u,'-v',f'{R}:/opt/ruby:ro','-v',f'{T}:/libs:ro','-v',f'{out}:/out:rw','-w',wd,'--entrypoint','bash','ruby-dev','-ec','ulimit -c 0; '+cmd]).returncode
def syntax():
    sec=(T/'build.ninja').read_text().split('build CMakeFiles/g9-server.dir/tools/g9-server.cpp.o:',1)[1].split('\n\n')[0]
    fl=[]
    for l in sec.splitlines():
        if l.startswith(('  INCLUDES = ','  DEFINES = ')): fl+=shlex.split(l.split(' = ',1)[1])
    return dock(shlex.join(['/opt/rocm/llvm/bin/clang++','-std=gnu++17','-fsyntax-only','-Wall','-Wno-unused-function','-DNDEBUG',*fl,'tools/g9-server.cpp']))
def api():
    (out/'api.log').unlink(missing_ok=True)
    cmd=sp.check_output(['ninja','-C',str(T),'-t','commands','g9-api-test'],text=True)
    cc,ld=[shlex.split(x) for x in cmd.splitlines() if 'g9-api-test.cpp' in x]
    cc=cc[1:cc.index('-MD')]+['-O0','-c','/opt/ruby/tools/g9-api-test.cpp','-o','/out/api.o']
    ld=ld[2:-2]; ld[ld.index('-o')-1]='/out/api.o'; ld[ld.index('-o')+1]='/out/api'
    return dock(shlex.join(cc)+' && '+shlex.join(ld)+' && /out/api > /out/api.log; r=$?; grep -E "^FAIL|checks" /out/api.log; exit $r','/libs')
def small():
    # one build slot, the small programs compiled side by side inside it
    v='third_party/llama.cpp/vendor'; hl=out/'httplib.o'; js=[]
    fl=f'-std=c++17 -O0 -Wall -pthread -I. -Itools -Ithird_party/llama.cpp/common -Ithird_party/llama.cpp/include -Ithird_party/llama.cpp/ggml/include -Ithird_party/llama.cpp/src -ffunction-sections -fdata-sections -Wl,--gc-sections -I{v} -I{v}/cpp-httplib'
    names=[n for n in ['tools/g9-native-runtime-test.cpp','tests/api81_ws_cpu.cpp','tests/api81_management_cpu.cpp','tests/api81_cache_cpu.cpp','tests/api81_compact_cpu.cpp'] if Path(n).exists()]+sorted(str(p) for p in Path('tests').glob('api81_int_*.cpp'))
    if not names: return 0
    pre='' if hl.exists() else f'g++ -std=c++17 -O0 -pthread -c {v}/cpp-httplib/httplib.cpp -o {hl}; '
    par=' '.join(f'(g++ {fl} {n} {hl} -o {out}/{Path(n).stem}.exe && timeout 60 {out}/{Path(n).stem}.exe > {out}/{Path(n).stem}.log 2>&1 && echo "PASS {n}: $(tail -1 {out}/{Path(n).stem}.log)" || (echo "FAIL {n}"; tail -5 {out}/{Path(n).stem}.log; touch {out}/bad)) &' for n in names)
    (out/'bad').unlink(missing_ok=True)
    sp.run(q+['bash','-c',pre+par+' wait'])
    return int((out/'bad').exists())
def ossl():   # the encrypted compaction checks: headers of the installed Node (OpenSSL 3), the host's libcrypto; no download
    import glob
    inc=(glob.glob(os.path.expanduser('~/.local/opt/node-*/include/node'))+[''])[0]
    if not Path(inc,'openssl/evp.h').exists(): print('SKIP ossl: no OpenSSL headers'); return 0
    d=out/'ossl'; d.mkdir(exist_ok=True)
    if not (d/'openssl').exists(): (d/'openssl').symlink_to(inc+'/openssl')
    lib='/usr/lib/x86_64-linux-gnu/libcrypto.so.3'
    return sp.run(q+['bash','-c',f'g++ -std=c++17 -O0 -Wall -DG9_COMPACTION_OPENSSL -I. -Itools -I{d} -Ithird_party/llama.cpp/vendor tests/api81_compact_cpu.cpp {lib} -o {out}/compact_ssl && {out}/compact_ssl']).returncode
import threading, time
what=sys.argv[1:] or ['syntax','api','small','ossl']; F={'syntax':syntax,'api':api,'small':small,'ossl':ossl}; rc={}
def go(l):
    for w in l:
        if w in what: t=time.time(); rc[w]=F[w](); print(w,'rc',rc[w],'%.0fs'%(time.time()-t),flush=True)
ts=[threading.Thread(target=go,args=(l,)) for l in (['syntax','small'],['api','ossl'])]   # two of the three build slots at most
[t.start() for t in ts]; [t.join() for t in ts]
sys.exit(any(rc.values()))
