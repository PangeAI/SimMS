import json,sys,os,time,multiprocessing as mp
from pathlib import Path
import numpy as np
from worker import axes,mol,physical,write,D
L=R=solver=threshold=None
def setup(l,r,sol,thr):
    global L,R,solver,threshold
    L=[mol(v) for v in l];R=[mol(v) for v in r]
    solver=sol;threshold=thr
    from myopic_mces.myopic_mces import MCES
    from rdkit import Chem
    MCES(Chem.MolFromSmiles('CCC'),Chem.MolFromSmiles('CC'),solver=sol,threshold=thr,solver_options={'threads':1,'msg':False,'gapRel':0})
    ready.put(True)
def chunk(i):
    from myopic_mces.myopic_mces import MCES
    j=min(len(L)*len(R),i+8)
    vals=[]
    for k in range(i,j):
        a,b=divmod(k,len(R))
        _,d,_,mode=MCES(L[a],R[b],threshold=threshold,always_stronger_bound=True,solver=solver,solver_options={'threads':1,'msg':False,'gapRel':0})
        vals.append((d,int(mode)))
    return i,vals
if __name__=='__main__':
    name,thr,sol=sys.argv[1:];thr=float(thr)
    os.sched_setaffinity(0,physical()[:8])
    l,r=axes(name);pairs=len(l)*len(r)
    stem=f'{name}__{thr:g}__oracle_{sol}'
    ctx=mp.get_context('fork');ready=ctx.Queue()
    alltimes=[]
    for rep in range(3):
        vals=np.full(pairs,np.nan);modes=np.full(pairs,-1,np.int8)
        with ctx.Pool(8,initializer=setup,initargs=(l,r,sol,thr)) as pool:
            for _ in range(8):ready.get(timeout=90)
            t=time.monotonic();last=t;done=0
            def snapshot(status):
                tm=time.monotonic()-t; valid=modes>=0
                D.mkdir(parents=True,exist_ok=True)
                fn=D/(stem+'.npz')
                tmp=D/(stem+'.tmp')
                with tmp.open('wb') as f:np.savez_compressed(f,score=vals.reshape(len(l),len(r)),mode=modes.reshape(len(l),len(r)))
                tmp.replace(fn)
                write(D/(stem+'.json'),dict(name=name,threshold=thr,solver=sol,threads=8,affinity=sorted(os.sched_getaffinity(0)),status=status,pairs=pairs,completed=done,exact_hits=int(sum(modes[valid]==1)),seconds=alltimes,elapsed_seconds=tm,shape=[len(l),len(r)],snapshot_in_wall=True))
            snapshot('partial')
            for i,rows in pool.imap_unordered(chunk,range(0,pairs,8)):
                ar=np.asarray(rows);j=i+len(rows);vals[i:j]=ar[:,0];modes[i:j]=ar[:,1];done+=len(rows)
                if time.monotonic()-last>4:
                    snapshot('partial');last=time.monotonic()
            elapsed=time.monotonic()-t;alltimes.append(elapsed)
            assert done==pairs
            snapshot('complete')
        if alltimes[0]>=30:break
