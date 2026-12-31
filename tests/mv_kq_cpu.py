"""G9_MV_KQ on the CPU: the compiled k_mv_kq kernels against the compiled k_mv_q8 and the arithmetic written out, bit for bit.
  mv_kq_cpu.py OLD.dis NEW.dis [SEED]    listings of llvm-objdump -d --mcpu=gfx906: mv.hip's code object, mv_kq.hip's (4 min)
The code objects: gfx906-tooling/do/kdiff.py --extract FILE.hip.o OUT.co"""
import sys, struct, re, time
import numpy as np
from mv_kq_emu import *
OLD=load_dis(sys.argv[1],['k_mv_q8IL9ggml_type12ELi1E','k_mv_q8IL9ggml_type13ELi1E']); NEW=load_dis(sys.argv[2],['k_mv_kqIL'])
def pick(d,s): return next(v for k,v in d.items() if s in k)
rng=np.random.default_rng(int(sys.argv[3]) if len(sys.argv)>3 else 1)
def halves(n,lo,hi): return (np.exp(rng.uniform(np.log(lo),np.log(hi),n))).astype(np.float16)
def scalar(q5,W,Y,nsb,S,SG,gy):
    """vec_dot_q{4,5}_K_q8_1 written out, fp32, one op at a time. W[nsb][words][64], Y[nsb*8][36] bytes. Sums of the waves of block gy."""
    f=F; tot=np.zeros(64,F)
    for wv in range(S):
        acc=np.zeros(64,F)
        for j in range(gy*S+wv,nsb,SG):
            w=W[j]; dm=w[0]; d=h2f(dm&U(65535)); dmin=h2f(dm>>U(16)); sc16=[(w[1+i//2]>>U(16*(i%2)))&U(65535) for i in range(6)]; s=np.zeros(64,F)
            for p in range(4):
                a0,a2,a4=sc16[p&1],sc16[(p&1)+2],sc16[(p&1)+4]
                x0=(a0&U(0x3f3f)) if p<2 else (a4&U(0x0f0f))|((a0&U(0xc0c0))>>U(2)); x1=(a2&U(0x3f3f)) if p<2 else ((a4>>U(4))&U(0x0f0f))|((a2&U(0xc0c0))>>U(2))
                for k in range(4):
                    sd=np.zeros(64,F); sm=np.zeros(64,F)
                    for i in range(2):
                        b=Y[8*j+2*p+i]; yd=h2f(np.frombuffer(b[:2].tobytes(),np.uint16))[0]; q=b[4:].view(np.int8).astype(np.int64)
                        dot=np.zeros(64,np.int64); ys=0
                        for h in range(2):
                            word=w[(12 if q5 else 4)+8*p+k+4*h]; code=(word>>U(4*i))&U(0x0f0f0f0f)
                            if q5: code=code|(((w[4+k+4*h]>>U(2*p+i))<<U(4))&U(0x10101010))
                            for z in range(4): dot+=((code>>U(8*z))&U(255)).astype(np.int64)*q[4*k+16*h+z]; ys+=q[4*k+16*h+z]
                        scale=((x0>>U(8*i))&U(255)).astype(np.int64); mn=((x1>>U(8*i))&U(255)).astype(np.int64)
                        sd=sd+yd*(dot*scale).astype(F); sm=sm+yd*(ys*mn).astype(F)
                    s=s+(d*sd-dmin*sm)
            acc=acc+s
        tot=tot+acc
    return tot
def case(q5,nt,nsb,S,ks,edge=False,rows=130,ycut=0,sc=True):
    WN=44 if q5 else 36; n_rg=(rows+63)//64; rgb=nsb*WN*256
    raw=rng.integers(0,2**32,(n_rg,nsb,WN,64),dtype=np.uint64).astype(U)
    if edge: raw[rng.random(raw.shape)<.3]=0xffffffff; raw[rng.random(raw.shape)<.2]=0
    n=n_rg*nsb*64
    d=halves(n,1e-7,.3).view(np.uint16).astype(U); m=halves(n,1e-7,.3).view(np.uint16).astype(U); m[rng.random(n)<.1]=0
    raw[:,:,0,:]=(d|(m<<U(16))).reshape(n_rg,nsb,64)
    mem_w=np.zeros((n_rg,nsb,WN*64),U)
    for q in range(WN//4):
        for i in range(4): mem_w[:,:,q*256+i:(q+1)*256:4]=raw[:,:,4*q+i,:]
    ys=nsb*8+ycut   # blocks between columns
    Y=np.zeros(((nt-1)*ys+nsb*8,36),np.uint8); nb=len(Y)
    Y[:,4:]=(rng.choice([-127,127],(nb,32)) if edge else rng.integers(-127,128,(nb,32))).astype(np.int8).view(np.uint8)
    dh=halves(nb,6e-8,1.0); dh[rng.random(nb)<.05]=0; Y[dh==0,4:]=0
    Y[:,:2]=dh.view(np.uint8).reshape(nb,2); Y[:,2:4]=rng.integers(0,250,(nb,2))
    def run(prog,y0,NT,layout,gx,gy):
        mem=Mem(); mem.add(mem_w,0x7f0000000000+0xfffff000); mem.add(Y,0x7e0000000000+0xffffff00); os_=rows+7; ps=os_*NT+5
        out=np.full(ps*ks,0x7fc00001,U); mem.add(out,0x7d00fffff000)
        a=dict(W=0x7f0000000000+0xfffff000,y=0x7e0000000000+0xffffff00+36*y0,ys=ys,out=0x7d00fffff000,os=os_,N=rows,nsb=nsb,rgb=rgb,ps=ps,S=S,ks=ks)
        k=np.zeros(256,np.uint8); b=layout(a); k[:len(b)]=np.frombuffer(b,np.uint8); mem.add(k,0x10000)
        ws=group(prog,mem,0x10000,gx,gy,S); return out,ws,os_,ps
    old=lambda a: struct.pack('<QQqQqiiiiQq',a['W'],a['y'],a['ys'],a['out'],a['os'],a['N'],a['nsb'],0,0,a['rgb'],a['ps'])+struct.pack('<IIIHHH',n_rg,ks,1,64*S,1,1)
    new=lambda a: struct.pack('<QQqQqiiixxxxQqii',a['W'],a['y'],a['ys'],a['out'],a['os'],a['N'],a['nsb']//(S*ks),a['nsb']%(S*ks),a['rgb'],a['ps'],S,S*ks)
    P=pick(NEW,'k_mv_kqILb%dELi%dE'%(q5,nt)); O=pick(OLD,'type1%dELi1E'%(3 if q5 else 2)); stat=None
    for gx in range(n_rg):
        for gy in range(ks):
            o,ws,os_,ps=run(P,0,nt,new,gx,gy); lo,hi=64*gx,min(rows,64*gx+64); stat=ws[0]; seen=np.zeros(len(o),bool)
            for c in range(nt):
                e,_,_,_=run(O,c*ys,1,old,gx,gy); base=gy*ps+c*os_; a=o[base+lo:base+hi]; b=e[gy*(rows+7+5)+lo:gy*(rows+12)+hi]; seen[base+lo:base+hi]=True
                assert (a==b).all(),('DIFF',q5,nt,nsb,S,ks,gx,gy,c,int((a!=b).sum()),a[:4].view(F),b[:4].view(F))
                if sc and gx==0: r=scalar(q5,raw[gx],Y[c*ys:c*ys+8*nsb],nsb,S,S*ks,gy).view(U)[:hi-lo]; assert (r==a).all(),('SCALAR',(r!=a).sum())
            assert (o[~seen]==0x7fc00001).all()   # nothing else written
    n=stat.n; val=sum(v for k,v in n.items() if k[0]=='v'); return dict(valu=val,maxv=max(w.maxv for w in ws))
if __name__=='__main__':
    t=time.time(); cnt=0
    for q5 in(0,1):
        for nt in(1,2,3,4):
            for nsb,S,ks,edge,ycut in((68,8,1,0,0),(20,8,1,1,0),(8,8,1,0,3),(9,8,1,0,0),(17,8,2,0,0),(5,5,1,1,0),(3,1,1,0,1),(24,4,3,0,0)):
                r=case(q5,nt,nsb,S,ks,bool(edge),rows=130 if nsb<30 else 64,ycut=ycut); cnt+=1
                if nsb==68: print('Q%d_K'%(4+q5),nt,'columns ok; wave 0:',r,flush=True)
    print('PASS',cnt,'shapes, new machine code == old machine code == scalar reference, bit for bit; %.0f s'%(time.time()-t))
