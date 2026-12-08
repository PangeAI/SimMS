"""Instrument only a separate call. Threaded worker times are summed, not additive wall time."""
from collections import Counter
from time import perf_counter
from threading import Lock
import numpy as np
from simms.similarity import _mces_engine as eng, _mces_milp as mip

def install():
    stat=Counter(); lock=Lock(); undo=[]
    def wrap(module, key, label, report=None):
        old=getattr(module,key)
        def wrapped(*args,**kwargs):
            start=perf_counter()
            result=old(*args,**kwargs)
            elapsed=perf_counter()-start
            group=label(args) if callable(label) else label
            counts=report(args,result) if report else {}
            with lock:
                stat[group+'.calls']+=1
                stat[group+'.seconds']+=elapsed
                for k,v in counts.items():stat[group+'.'+k]+=int(v)
            return result
        setattr(module,key,wrapped)
        undo.append((module,key,old))
    wrap(eng,'pack','graph_pack')
    wrap(eng.Engine,'solve','engine',lambda a,r:dict(unique_pairs=len(a[1]),identities=sum(a[1]==a[2]),exact=sum(r[1])))
    wrap(eng.Engine,'screen','histogram',lambda a,r:dict(input=len(r),survivors=np.count_nonzero(r)))
    wrap(eng,'front','hungarian_2opt_dfs',lambda a,r:dict(input=len(r),bound_rejected=sum(r[:,1]==-2),pending=sum((r[:,1]==-1)&(r[:,0]<=a[3])),oversize=sum(r[:,1]==-3),solved=sum((r[:,1]>=0)&(r[:,1]<=a[3]))))
    wrap(eng,'count_models','count_models')
    wrap(eng,'pack_models','pack_models')
    wrap(eng,'iterate',lambda a:'pdhg_'+str(a[2])+('_cuda' if a[3] else '_cpu'),lambda a,r:dict(input=len(a[1])-1))
    last={'pass':0}
    # Engine processes PDHG batches sequentially. verify updates the values array in place.
    old=eng.iterate
    def remember(*a,**kw):
        last['pass']=a[2];return old(*a,**kw)
    undo.append((eng,'iterate',old));eng.iterate=remember
    wrap(eng,'verify',lambda a:'verify_'+str(last['pass']),lambda a,r:dict(input=len(a[1]),survivors=sum(a[8][:,1]==-1)))
    wrap(eng,'solve_milp','tail_pair')
    wrap(mip,'_ring_disjunction','ring_disjunction',lambda a,r:dict(eligible_pairs=bool(r),branches=len(r)))
    wrap(mip,'linprog','ring_highs_lp')
    wrap(mip,'vstack','constraint_stack',lambda a,r:dict(ring_rows=int(np.all(a[0][1]>=0) and np.any(a[0][1]>0))))
    wrap(mip,'milp','highs_milp')
    def close():
        for m,k,v in reversed(undo):setattr(m,k,v)
        return dict(stat)
    return close

def sweep_counters(onprogress=None):
    """Count terminal PDHG survivors and real scipy.optimize.milp calls without an additional expensive run."""
    stat=Counter();lock=Lock()
    import threading
    old_verify,old_milp,old_tail=eng.verify,mip.milp,eng.solve_milp
    stopped=threading.Event()
    def heartbeat():
        while not stopped.wait(15):
            with lock:snapshot=dict(stat)
            if onprogress:onprogress(snapshot)
    thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
    def tail(*args,**kwargs):
        with lock:stat['tail_pair.started']+=1
        try:return old_tail(*args,**kwargs)
        finally:
            with lock:stat['tail_pair.completed']+=1
    def verify(*args):
        result=old_verify(*args)
        if args[-1]:
            stat['verify_768.calls']+=1
            stat['verify_768.input']+=len(args[8])
            stat['verify_768.survivors']+=int(np.count_nonzero(args[8][:,1]==-1))
        return result
    def milp(*args,**kwargs):
        t=perf_counter()
        with lock:stat['highs_milp.started']+=1
        try:return old_milp(*args,**kwargs)
        finally:
            dt=perf_counter()-t
            with lock:stat['highs_milp.calls']+=1;stat['highs_milp.seconds']+=dt
    eng.verify=verify;mip.milp=milp;eng.solve_milp=tail
    def close():
        stopped.set();thread.join()
        eng.verify=old_verify;mip.milp=old_milp;eng.solve_milp=old_tail
        return dict(stat)
    return close
