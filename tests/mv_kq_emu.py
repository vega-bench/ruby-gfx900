"""Runs gfx906 kernels from an llvm-objdump listing on the CPU: 64 lanes a wave, all waves of a group, LDS, bounds-checked memory.
Strict about waits: the target of a load may not be touched until an s_waitcnt has proven it arrived (scalar loads: count 0)."""
import re, struct, sys
import numpy as np
np.seterr(all='ignore')
U=np.uint32; F=np.float32; I=np.int32
M32=0xffffffff

def load_dis(path, want):
    out={}; cur=None
    for l in open(path):
        m=re.match(r'([0-9a-f]+) <(.+)>:$',l)
        if m: cur=m[2] if any(w in m[2] for w in want) else None; 
        if m:
            if cur: out[cur]=[]
            continue
        if cur and '//' in l:
            t,c=l.split('//',1); a=int(c.split(':')[0],16)
            b=re.search(r'<.*\+0x([0-9a-f]+)>',c)
            out[cur].append((a,t.strip(),int(b[1],16) if b else None))
    return out

class Mem:
    def __init__(s): s.seg=[]
    def add(s,arr,base): s.seg.append((base,arr.view(np.uint8).reshape(-1))); return base
    def find(s,a,n):
        for b,x in s.seg:
            if b<=a and a+n<=b+len(x): return x,a-b
        raise Exception('bad address %x +%d'%(a,n))
    def rd(s,a,n): x,o=s.find(a,n*4); assert a%4==0; return np.frombuffer(x[o:o+4*n].tobytes(),U)
    def wr(s,a,v): x,o=s.find(a,4); x[o:o+4]=np.frombuffer(struct.pack('<I',int(v)),np.uint8)

def h2f(u16): return np.asarray(u16,np.uint16).view(np.float16).astype(F)
def ftz(x):   # v_mad / v_mac flush subnormals: report any
    b=x.view(U)&0x7fffffff
    if ((b!=0)&(b<0x00800000)).any(): raise Exception('subnormal in v_mad/v_mac')
    return x

class Wave:
    def __init__(w,prog,mem,lds,sg,tid):
        w.p=prog; w.m=mem; w.lds=lds; w.s=dict(sg); w.v={0:tid.astype(U)}; w.exec=M32|(M32<<32); w.vcc=0; w.scc=0
        w.pc=0; w.vq=[]; w.sq=[]; w.pv=set(); w.ps=set(); w.n={}; w.maxv=0
    # operands
    def rs(w,r):
        if r in w.ps: raise Exception('SGPR s%d read before its wait @%x'%(r,w.p[w.pc][0]))
        return w.s[r]
    def gets(w,t):
        t=t.strip()
        if t=='vcc': return w.vcc
        if t=='exec': return w.exec
        m=re.fullmatch(r's(\d+)',t)
        if m: return w.rs(int(m[1]))
        m=re.fullmatch(r's\[(\d+):(\d+)\]',t)
        if m: return sum(w.rs(r)<<(32*(r-int(m[1]))) for r in range(int(m[1]),int(m[2])+1))
        v=int(t,0); return v&M32 if v>=0 or v<-2**31 else v&((1<<64)-1)
    def sets(w,t,v,n=1):
        if t=='vcc': w.vcc=v&((1<<64)-1); return
        if t=='exec': w.exec=v&((1<<64)-1); return
        a=int(re.search(r'\d+',t)[0]); k=2 if '[' in t else 1
        for i in range(k):
            if a+i in w.ps: raise Exception('SGPR overwritten while loading')
            w.s[a+i]=(v>>(32*i))&M32
    def getv(w,t,f=False):
        t=t.strip()
        if t=='neg(0)': return np.full(64,0x80000000,U)
        neg=t.startswith('-v') or t.startswith('-s')
        if neg: t=t[1:]
        m=re.fullmatch(r'v(\d+)',t)
        if m:
            r=int(m[1])
            if r in w.pv: raise Exception('v%d read before its wait @%x %s'%(r,w.p[w.pc][0],w.p[w.pc][1]))
            if r not in w.v: raise Exception('v%d never written @%x %s'%(r,w.p[w.pc][0],w.p[w.pc][1]))
            x=w.v[r]
        elif re.fullmatch(r'-?\d+\.\d+',t): x=np.full(64,F(float(t)).view(U),U)
        else: x=np.full(64,w.gets(t)&M32,U)
        return x^U(0x80000000) if neg else x
    def setv(w,t,x):
        r=int(re.fullmatch(r'v(\d+)',t.strip())[1]); w.maxv=max(w.maxv,r)
        if r in w.pv: raise Exception('v%d written while loading @%x'%(r,w.p[w.pc][0]))
        x=np.asarray(x); x=x.view(U) if x.dtype in(F,I) else x.astype(U)
        e=w.emask()
        w.v[r]=x.copy() if e.all() else np.where(e,x,w.v.get(r,np.zeros(64,U)))
    def emask(w): return np.array([(w.exec>>i)&1 for i in range(64)],bool) if w.exec!=(1<<64)-1 else np.ones(64,bool)
    def mask(w,b): b=b&w.emask(); return sum(1<<int(i) for i in np.nonzero(b)[0])
    def run(w):
        """until s_barrier (True) or s_endpgm (False)"""
        while True:
            a,t,br=w.p[w.pc]; op,_,r=t.partition(' '); w.n[op]=w.n.get(op,0)+1
            if op=='s_endpgm': return False
            if op=='s_barrier':
                assert not w.sq; w.pc+=1; return True
            w.step(op,r.strip(),br)
            w.pc+=1
    def jump(w,br):
        a=w.p[0][0]+br; w.pc=w.idx[a]-1
    def step(w,op,r,br):
        A=[x.strip() for x in re.split(r',\s*(?![^\[]*\])',r)] if r else []
        s32=lambda x: x-(1<<32) if x>>31 else x
        G=w.gets
        if op[0]=='s':
            if op=='s_waitcnt':
                m=re.search(r'vmcnt\((\d+)\)',r)
                if m:
                    while len(w.vq)>int(m[1]):
                        for reg,val in w.vq.pop(0): w.pv.discard(reg); w.v[reg]=val
                m=re.search(r'lgkmcnt\((\d+)\)',r)
                if m:
                    n=int(m[1])
                    if n==0 or all(k=='ds' for k,_ in w.sq):
                        while len(w.sq)>n:
                            k,l=w.sq.pop(0)
                            for reg,val in l:
                                if k=='ds': w.pv.discard(reg); w.v[reg]=val
                                else: w.ps.discard(reg); w.s[reg]=val
                return
            if op=='s_nop': return
            if op.startswith('s_load_dword'):
                n=int((re.search(r'x(\d+)$',op) or [0,1])[1]); b=re.search(r'\d+',A[0]); d=int(b[0])
                off=G(A[2].split()[0]); 
                if 'offset:' in A[2]: off+=int(A[2].split('offset:')[1],0)
                v=w.m.rd(G(A[1])+off,n); l=[(d+i,int(v[i])) for i in range(n)]
                for reg,_ in l:
                    assert reg not in w.ps; w.ps.add(reg)
                w.sq.append(('s',l)); return
            if op.startswith('s_cbranch') or op=='s_branch':
                c={'s_branch':1,'s_cbranch_scc0':not w.scc,'s_cbranch_scc1':w.scc,'s_cbranch_execz':w.exec==0,'s_cbranch_vccnz':w.vcc!=0,
                   's_cbranch_vccz':w.vcc==0,'s_cbranch_execnz':w.exec!=0}[op]
                if c: w.jump(br)
                return
            if op.startswith('s_cmp'):
                x,y=G(A[0]),G(A[1]); _,_,c,ty=op.split('_')
                if ty=='i32': x,y=s32(x),s32(y)
                w.scc=int({'eq':x==y,'lg':x!=y,'lt':x<y,'gt':x>y,'le':x<=y,'ge':x>=y}[c]); return
            d=A[0]; x=G(A[1]) if len(A)>1 else 0; y=G(A[2]) if len(A)>2 else 0
            if op in('s_add_u32','s_add_i32'):
                z=x+y; w.scc=int(z>M32) if op[-3]=='u' else int((s32(x)+s32(y))!=s32(z&M32)); w.sets(d,z&M32)
            elif op=='s_addc_u32': z=x+y+w.scc; w.scc=int(z>M32); w.sets(d,z&M32)
            elif op in('s_sub_u32','s_sub_i32'): w.scc=int(y>x) if op[-3]=='u' else 0; w.sets(d,(x-y)&M32)
            elif op=='s_mulk_i32': w.sets(d,(G(d)*x)&M32)
            elif op=='s_addk_i32': w.sets(d,(G(d)+x)&M32)
            elif op=='s_mul_i32': w.sets(d,(x*y)&M32)
            elif op=='s_mul_hi_u32': w.sets(d,(x*y)>>32)
            elif op=='s_mul_hi_i32': w.sets(d,((s32(x)*s32(y))>>32)&M32)
            elif op=='s_lshr_b32': z=x>>(y&31); w.scc=int(z!=0); w.sets(d,z)
            elif op=='s_lshl_b32': z=(x<<(y&31))&M32; w.scc=int(z!=0); w.sets(d,z)
            elif op=='s_lshl_b64': z=(x<<(y&63))&((1<<64)-1); w.scc=int(z!=0); w.sets(d,z)
            elif op=='s_bfe_u32': z=(x>>(y&31))&((1<<((y>>16)&127))-1); w.scc=int(z!=0); w.sets(d,z)
            elif op in('s_and_b32','s_and_b64'): z=x&y; w.scc=int(z!=0); w.sets(d,z)
            elif op in('s_or_b32','s_or_b64'): z=x|y; w.scc=int(z!=0); w.sets(d,z)
            elif op=='s_not_b32': z=~x&M32; w.scc=int(z!=0); w.sets(d,z)
            elif op in('s_mov_b32','s_mov_b64'): w.sets(d,x)
            elif op=='s_movk_i32': w.sets(d,x&M32)
            elif op=='s_cselect_b32': w.sets(d,x if w.scc else y)
            elif op=='s_cselect_b64': w.sets(d,(x if w.scc else y))
            elif op=='s_and_saveexec_b64': w.sets(d,w.exec); w.exec&=x; w.scc=int(w.exec!=0)
            elif op=='s_andn2_b64': z=x&~y; w.scc=int(z!=0); w.sets(d,z)
            else: raise Exception('op '+op+' '+r)
            return
        if op.startswith('global_load'):
            n=int((re.search(r'x(\d+)$',op) or [0,1])[1]); d=int(re.search(r'\d+',A[0])[0]); w.maxv=max(w.maxv,d+n-1)
            f=A[2].split(); off=int(next((q[7:] for q in f if q.startswith('offset:')),'0'),0); assert -4096<=off<4096
            if f[0]=='off':
                lo=int(re.search(r'\d+',A[1])[0]); ad=w.getv('v%d'%lo).astype(np.uint64)|(w.getv('v%d'%(lo+1)).astype(np.uint64)<<np.uint64(32)); ad=[int(q)+off for q in ad]
            else: b=G(f[0]); ad=[b+int(q)+off for q in w.getv(A[1])]
            e=w.emask(); V=np.stack([w.m.rd(q,n) if e[i] else np.zeros(n,U) for i,q in enumerate(ad)])
            l=[(d+i,V[:,i].copy()) for i in range(n)]
            for reg,_ in l:
                if reg in w.pv: raise Exception('v%d loaded twice'%reg)
                w.pv.add(reg)
            w.vq.append(l); assert len(w.vq)<=63; return
        if op=='global_store_dword':
            lo=int(re.search(r'\d+',A[0])[0]); ad=w.getv('v%d'%lo).astype(np.uint64)|(w.getv('v%d'%(lo+1)).astype(np.uint64)<<np.uint64(32))
            f=A[2].split(); assert f[0]=='off'; off=int(next((q[7:] for q in f if q.startswith('offset:')),'0'),0); x=w.getv(A[1])
            for i in np.nonzero(w.emask())[0]: w.m.wr(int(ad[i])+off,x[i])
            return
        if op.startswith('ds_'):
            off=int((re.search(r'offset:(\d+)',r) or [0,0])[1])
            if op=='ds_write_b32':
                a=(w.getv(A[0])+U(off)); x=w.getv(A[1].split()[0])
                for i in np.nonzero(w.emask())[0]: w.lds[int(a[i])//4]=x[i]
                w.sq.append(('ds',[]))
            elif op=='ds_read_b32':
                a=(w.getv(A[1].split()[0])+U(off)); d=int(A[0][1:]); assert d not in w.pv; w.pv.add(d); w.sq.append(('ds',[(d,w.lds[(a//4).astype(int)].copy())]))
            elif op=='ds_read2st64_b32':
                a=w.getv(A[1].split()[0]); d=int(re.search(r'\d+',A[0])[0])
                o0=int((re.search(r'offset0:(\d+)',r) or [0,0])[1]); o1=int((re.search(r'offset1:(\d+)',r) or [0,0])[1])
                w.pv|={d,d+1}; w.sq.append(('ds',[(d,w.lds[((a+U(o0*256))//4).astype(int)].copy()),(d+1,w.lds[((a+U(o1*256))//4).astype(int)].copy())]))
            elif op=='ds_write2st64_b32':
                a=w.getv(A[0]); o0=int((re.search(r'offset0:(\d+)',r) or [0,0])[1]); o1=int((re.search(r'offset1:(\d+)',r) or [0,0])[1])
                x=w.getv(A[1]); y=w.getv(A[2].split()[0])
                for i in np.nonzero(w.emask())[0]: w.lds[(int(a[i])+o0*256)//4]=x[i]; w.lds[(int(a[i])+o1*256)//4]=y[i]
                w.sq.append(('ds',[]))
            else: raise Exception(op+' '+r)
            return
        # vector ALU
        base=re.sub(r'_(e32|e64)$','',op); sd='_sdwa' in op
        if base=='v_readfirstlane_b32':
            x=w.getv(A[1]); w.sets(A[0],int(x[int(np.nonzero(w.emask())[0][0])])); return
        if base=='v_readlane_b32': w.sets(A[0],int(w.getv(A[1])[w.gets(A[2])&63])); return
        mods=''
        if sd or 'op_sel' in r:
            i=min(r.find(q) for q in(' dst_sel',' op_sel') if r.find(q)>=0); mods=r[i:]; A=[x.strip() for x in re.split(r',\s*(?![^\[]*\])',r[:i])]
        def sel(x,k):
            m=re.search(r'src%d_sel:(\w+)'%k,mods); q=m[1] if m else 'DWORD'
            return x if q=='DWORD' else (x>>U(8*int(q[5:])))&U(255) if q[:4]=='BYTE' else (x>>U(16*int(q[5:])))&U(65535)
        if sd: base=base[:-5]; assert 'dst_sel:DWORD' in mods
        if base.startswith('v_cmp_'):
            _,_,c,ty=base.split('_'); x,y=w.getv(A[1]),w.getv(A[2])
            if ty=='i32': x,y=x.view(I),y.view(I)
            b={'eq':x==y,'ne':x!=y,'lt':x<y,'gt':x>y,'le':x<=y,'ge':x>=y}[c]; w.sets(A[0],w.mask(b)); return
        if base in('v_add_co_u32','v_addc_co_u32'):
            z=w.getv(A[2]).astype(np.uint64)+w.getv(A[3]).astype(np.uint64)
            if base[5]=='c': z=z+np.array([(w.gets(A[4])>>i)&1 for i in range(64)],np.uint64)
            w.setv(A[0],(z&np.uint64(M32)).astype(U)); w.sets(A[1],w.mask(z>M32)); return
        if base=='v_cndmask_b32':
            b=np.array([(w.gets(A[3])>>i)&1 for i in range(64)],bool); w.setv(A[0],np.where(b,w.getv(A[2]),w.getv(A[1]))); return
        if base=='v_lshlrev_b64':
            lo=int(re.search(r'\d+',A[2])[0]); x=w.getv('v%d'%lo).astype(np.uint64)|(w.getv('v%d'%(lo+1)).astype(np.uint64)<<np.uint64(32)); x=x<<np.uint64(w.gets(A[1]))
            d=int(re.search(r'\d+',A[0])[0]); w.setv('v%d'%d,(x&np.uint64(M32)).astype(U)); w.setv('v%d'%(d+1),(x>>np.uint64(32)).astype(U)); return
        if base=='v_mad_u64_u32':
            lo=int(re.search(r'\d+',A[4])[0]); c=w.getv('v%d'%lo).astype(np.uint64)|(w.getv('v%d'%(lo+1)).astype(np.uint64)<<np.uint64(32))
            z=w.getv(A[2]).astype(np.uint64)*w.getv(A[3]).astype(np.uint64)+c; d=int(re.search(r'\d+',A[0])[0])
            w.setv('v%d'%d,(z&np.uint64(M32)).astype(U)); w.setv('v%d'%(d+1),(z>>np.uint64(32)).astype(U)); return
        X=[w.getv(q) for q in A[1:]]
        if sd: X=[sel(x,k) for k,x in enumerate(X)]
        f=lambda k:X[k].view(F)
        if base=='v_fma_mix_f32':
            hi=[int(q) for q in re.search(r'op_sel_hi:\[(.*?)\]',mods)[1].split(',')]; lo=re.search(r'op_sel:\[(.*?)\]',mods); lo=[int(q) for q in lo[1].split(',')] if lo else [0,0,0]
            assert A[3]=='neg(0)'; a=[h2f((X[k]>>U(16*lo[k]))&U(65535)) if hi[k] else f(k) for k in range(2)]
            z=a[0]*a[1]
        elif base=='v_mad_f32': z=ftz(ftz(f(0)*f(1))+f(2))
        elif base=='v_mac_f32': z=ftz(ftz(f(0)*f(1))+w.getv(A[0]).view(F))
        elif base=='v_mul_f32': z=f(0)*f(1)
        elif base=='v_add_f32': z=f(0)+f(1)
        elif base=='v_sub_f32': z=f(0)-f(1)
        elif base=='v_cvt_f32_i32': z=X[0].view(I).astype(F)
        elif base=='v_cvt_f32_f16': z=h2f(X[0]&U(65535))
        elif base.startswith('v_cvt_f32_ubyte'): z=((X[0]>>U(8*int(base[-1])))&U(255)).astype(F)
        elif base=='v_dot4_i32_i8':
            s=X[2].view(I).astype(np.int64)
            a=X[0].copy().view(np.int8).reshape(64,4).astype(np.int64); b=X[1].copy().view(np.int8).reshape(64,4).astype(np.int64); z=((s+(a*b).sum(1))&M32).astype(U)
        elif base=='v_mul_lo_u32': z=((X[0].astype(np.uint64)*X[1].astype(np.uint64))&np.uint64(M32)).astype(U)
        elif base=='v_mul_u32_u24': z=((X[0]&U(0xffffff)).astype(np.uint64)*(X[1]&U(0xffffff)).astype(np.uint64)&np.uint64(M32)).astype(U)
        elif base=='v_mad_u32_u24': z=(((X[0]&U(0xffffff)).astype(np.uint64)*(X[1]&U(0xffffff)).astype(np.uint64)+X[2])&np.uint64(M32)).astype(U)
        elif base=='v_mul_lo_u16': z=(X[0]*X[1])&U(65535)
        elif base=='v_sub_u16': z=(X[0]-X[1])&U(65535)
        elif base=='v_and_b32': z=X[0]&X[1]
        elif base=='v_or_b32': z=X[0]|X[1]
        elif base=='v_mov_b32': z=X[0]
        elif base=='v_lshrrev_b32': z=X[1]>>(X[0]&U(31))
        elif base=='v_lshlrev_b32': z=X[1]<<(X[0]&U(31))
        elif base=='v_ashrrev_i32': z=X[1].view(I)>>(X[0]&U(31)).view(I)
        elif base=='v_lshrrev_b16': z=(X[1]&U(65535))>>(X[0]&U(15))
        elif base=='v_lshlrev_b16': z=((X[1]&U(65535))<<(X[0]&U(15)))&U(65535)
        elif base=='v_bfe_u32': z=(X[0]>>(X[1]&U(31)))&((U(1)<<(X[2]&U(31)))-U(1))
        elif base=='v_bfe_i32': n=int(X[2][0])&31; z=((X[0]>>(X[1]&U(31)))<<U(32-n)).view(I)>>I(32-n)
        elif base=='v_bfi_b32': z=(X[0]&X[1])|(~X[0]&X[2])
        elif base=='v_and_or_b32': z=(X[0]&X[1])|X[2]
        elif base=='v_lshl_add_u32': z=(X[0]<<(X[1]&U(31)))+X[2]
        elif base=='v_lshl_or_b32': z=(X[0]<<(X[1]&U(31)))|X[2]
        elif base=='v_add_u32': z=X[0]+X[1]
        elif base=='v_add3_u32': z=X[0]+X[1]+X[2]
        elif base=='v_add_lshl_u32': z=(X[0]+X[1])<<(X[2]&U(31))
        else: raise Exception('op '+op+' '+r)
        w.setv(A[0],z)

def group(prog, mem, karg_addr, gx, gy, S):
    """one workgroup of S waves; the register set-up of a kernel with 4 private-buffer SGPRs, kernarg in s4:5, group ids in s6, s7"""
    lds=np.full(16384,0x7fc0dead,U); idx={a:i for i,(a,_,_) in enumerate(prog)}; ws=[]
    for k in range(S):
        sg={0:0,1:0,2:0,3:0,4:karg_addr&M32,5:karg_addr>>32,6:gx,7:gy}
        w=Wave(prog,mem,lds,sg,np.arange(64)+64*k); w.idx=idx; ws.append(w)
    live=list(ws)
    while live: live=[w for w in live if w.run()]
    return ws
