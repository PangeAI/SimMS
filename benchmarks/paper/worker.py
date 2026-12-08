import sys,os,json,time,threading,subprocess,hashlib,statistics,platform
from pathlib import Path
from importlib.metadata import version
from time import perf_counter
from contextlib import contextmanager
D=Path('results')
def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)
def cid():
    return sorted(os.sched_getaffinity(0))
def physical():
    found={}
    for cpu in cid():
        topo=Path('/sys/devices/system/cpu')/f'cpu{cpu}'/'topology'
        key=tuple((topo/x).read_text().strip() for x in ('physical_package_id','core_id'))
        found.setdefault(key,cpu)
    cpus=list(found.values())
    plan=D/'cpu_order.json'
    if plan.exists():
        ranked=json.loads(plan.read_text())['physical_cpu_order']
        cpus=[c for c in ranked if c in cpus]
    return cpus
def cpu_ticks():
    result={}
    for line in Path('/proc/stat').read_text().splitlines():
        words=line.split()
        if words and words[0].startswith('cpu') and words[0][3:].isdigit():
            t=list(map(int,words[1:9]))
            result[int(words[0][3:])]=(sum(t),t[3]+t[4],t[7])
    return result
def cpu_check(first,last,cores):
    totals=[last[c][0]-first[c][0] for c in cores];idle=[last[c][1]-first[c][1] for c in cores]
    stolen=sum(last[c][2]-first[c][2] for c in cores)
    return dict(idle_percent=100*sum(idle)/sum(totals) if sum(totals) else None,steal_ticks=stolen)
def proc(cmd):
    return subprocess.check_output(cmd,text=True).strip()
def mol(v):
    from rdkit import Chem
    return (Chem.MolFromInchi if v['field']=='INCHI' else Chem.MolFromSmiles)(v['raw'])
SUB={'gnps_disjoint_12k':('gnps_random_1m',12,1000),'gnps_random_100k':('gnps_random_1m',100,1000),'massspecgym_random_50k':('massspecgym_random_1m',50,1000),'massspecgym_analogs_20k':('massspecgym_analogs',200,100),'heavy_natural_products_10k':('heavy_natural_products',100,100),'gnps_random_10k':('gnps_random_1m',100,100),'gnps_cbc_2k':('gnps_random_1m',20,100)}
def _load_axes_bytes():
    import gzip
    for p in (Path('axes.json'), Path(__file__).resolve().parent / 'manifests' / 'axes.json', Path(__file__).resolve().parent / 'manifests' / 'axes.json.gz'):
        if p.exists():
            return gzip.decompress(p.read_bytes()) if p.suffix == '.gz' else p.read_bytes()
    raise FileNotFoundError('Could not find axes.json or manifests/axes.json.gz')
def axes(name):
    k,a,b=SUB.get(name,(name,None,None))
    p=json.loads(_load_axes_bytes())[k]
    start=100 if name=='gnps_disjoint_12k' else 0
    return p['left'][start:None if a is None else start+a],None if p['right'] is None else p['right'][:b]
def inspect():
    import torch,pulp,pynvml as nv
    from myopic_mces.myopic_mces import MCES
    from myopic_mces.filter_MCES import HAS_CPP
    from rdkit import Chem
    nv.nvmlInit(); h=nv.nvmlDeviceGetHandleByIndex(0)
    def clients():return [p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(h)]
    samples=[]; baseline=cpu_ticks()
    for i in range(5):
        samples.append(dict(compute_pids=clients(),gpu_util_pct=nv.nvmlDeviceGetUtilizationRates(h).gpu));time.sleep(1)
    last=cpu_ticks(); affinity=physical()
    idle={c:cpu_check(baseline,last,[c]) for c in affinity}
    ranked=sorted(affinity,key=lambda c:-(idle[c]['idle_percent'] or 0))
    write(D/'cpu_order.json',dict(physical_cpu_order=ranked,per_core_idle_baseline=idle))
    info=dict(axes_sha256=hashlib.sha256(_load_axes_bytes()).hexdigest(),python=platform.python_version(),versions={v:version(v) for v in ('numba','numba-cuda','simms-gpu','torch','numpy','rdkit','myopic-mces','highspy','pulp','scipy','matchms','nvidia-ml-py')},lscpu=proc(['lscpu']),physical_visible=len(physical()),cpu_affinity=cid(),cpu_max=Path('/sys/fs/cgroup/cpu.max').read_text().strip() if Path('/sys/fs/cgroup/cpu.max').exists() else None,meminfo=Path('/proc/meminfo').read_text(),torch_cuda=torch.version.cuda,driver=nv.nvmlSystemGetDriverVersion(),nvidia_smi=proc(['nvidia-smi']),idle_samples=samples,solvers=pulp.listSolvers(onlyAvailable=True),cpp=bool(HAS_CPP),solver_smoke={})
    write(D/'hardware.json',info)
    assert all(not r['compute_pids'] and r['gpu_util_pct']==0 for r in samples),'GPU not idle'
    for solver in ['HiGHS','COIN_CMD']:
        res=MCES(Chem.MolFromSmiles('CCC'),Chem.MolFromSmiles('CC'),solver=solver,threshold=10,solver_options={'threads':1,'msg':False,'gapRel':0})
        info['solver_smoke'][solver]=[float(res[1]),int(res[3])]
        write(D/'hardware.json',info)
        assert float(res[1])==1. and int(res[3])==1
def digest(*arrs):
    h=hashlib.sha256()
    for a in arrs:h.update(a.tobytes(order='C'))
    return h.hexdigest()
class Monitor:
    def __init__(self,gpu):
        self.nv=None; self.dev=None; self.pid=None; self.gpu=gpu
        try:
            import pynvml as nv
            nv.nvmlInit(); self.nv=nv; self.dev=nv.nvmlDeviceGetHandleByIndex(0)
            if self.clients():raise RuntimeError('pre-existing GPU compute clients')
        except Exception:
            if gpu:raise
    def clients(self):
        return [] if self.nv is None else self.nv.nvmlDeviceGetComputeRunningProcesses(self.dev)
    def bind(self):
        if self.gpu:
            from numba import cuda
            cuda.current_context()
            ps=self.clients()
            if len(ps)==1:self.pid=ps[0].pid
            elif len(ps)>1:raise RuntimeError('unexpected concurrent GPU clients')
    @contextmanager
    def sample(self):
        stats={'peak_process_vram_bytes':None,'foreign_pids':set(),'samples':0,'nvml_errors':0}
        stop=threading.Event()
        def tick():
            try:
                ps=self.clients()
                if self.gpu and self.pid is None and len(ps)==1:self.pid=ps[0].pid
                for p in ps:
                    if p.pid!=self.pid:stats['foreign_pids'].add(p.pid)
                    elif isinstance(p.usedGpuMemory,int) and 0<=p.usedGpuMemory<2**60:stats['peak_process_vram_bytes']=max(p.usedGpuMemory,stats['peak_process_vram_bytes'] or 0)
                if not self.gpu and not ps:stats['peak_process_vram_bytes']=0
                stats['samples']+=1
            except Exception:stats['nvml_errors']+=1
        def loop():
            while not stop.wait(.05):tick()
        tick();thread=threading.Thread(target=loop);thread.start()
        try:yield stats
        finally:
            stop.set();thread.join();tick();stats['foreign_pids']=sorted(stats['foreign_pids'])
def benchmark(name,threshold,backend,n,mode,profile):
    cpus=physical()[:n];assert len(cpus)==n
    os.sched_setaffinity(0,cpus)
    import numpy as np
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    from simms import MolecularGraphs
    from simms.similarity import CudaMyopicMCES
    from numba import set_num_threads
    set_num_threads(n)
    left,right=axes(name)
    t=perf_counter()
    x=[mol(v) for v in left];y=None if right is None else [mol(v) for v in right]
    parse=perf_counter()-t;t=perf_counter()
    a=MolecularGraphs.from_mols(x);b=None if y is None else MolecularGraphs.from_mols(y)
    prep=perf_counter()-t
    assert len(a.graphs)==len(a) and (b is None or len(b.graphs)==len(b))
    shape=(len(a),len(a) if b is None else len(b)); pairs=shape[0]*shape[1]
    namekey=f'{name}__{threshold:g}__{backend}{n}__{mode}'
    path=D/(namekey+'.json')
    attempt_path=D/(namekey+'__attempt.json')
    attempt=dict(panel=name,threshold=threshold,backend=backend,threads=n,mode=mode,shape=shape,phase='warmup',updated_epoch=time.time())
    if profile!=2:write(attempt_path,attempt)
    mon=Monitor(backend=='cuda')
    scorer=CudaMyopicMCES(backend=backend,threshold=threshold,always_stronger_bound=True,n_fallback_workers=n)
    mon.bind()
    def call(a,b):
        if mode=='sparse':return scorer.sparse_matrix(a,b,exact_only=True,progress_bar=False)
        return scorer.matrix(a,b,array_type='numpy',progress_bar=False)
    def result(r):
        if mode=='sparse':
            s,e=r.to_coo('score'),r.to_coo('exact')
            assert np.array_equal(s.row,e.row) and np.array_equal(s.col,e.col) and np.all(e.data)
            keys=s.row.astype('<i8')*shape[1]+s.col
            order=np.argsort(keys);keys=keys[order];score=s.data[order]
            assert not np.any(keys[1:]==keys[:-1])
            return keys,score,None
        vals=r['score'];flags=r['exact']
        return np.flatnonzero(flags).astype('<i8'),vals[flags],digest(vals.astype('<f8'),flags.astype('u1'))
    # Warm all compiled signatures on a fixed real GNPS slice, before the benchmark.
    l,r=axes('gnps_random_10k')
    w=MolecularGraphs.from_mols(map(mol,l[:20])); z=MolecularGraphs.from_mols(map(mol,r[:60]))
    call(w,z)
    # Exercise a known tail-heavy GNPS query at 10 to prime both PDHG and host fallback signatures.
    u,v=axes('gnps_random_1m')
    warm=CudaMyopicMCES(backend=backend,threshold=10.,n_fallback_workers=n)
    warm.sparse_matrix(MolecularGraphs.from_mols([mol(u[0]),mol(u[2])]),MolecularGraphs.from_mols([mol(v[j]) for j in (97,141,714,769,914,975,994)]),exact_only=True,progress_bar=False)
    count_during_call=profile==1 and ((threshold>=15 and name in ('gnps_random_1m','massspecgym_random_1m','massspecgym_analogs')) or (os.environ.get('PAPER_TIER')=='datacenter' and name=='massspecgym_10m'))
    if profile==2:
        entry=json.loads(path.read_text())
        assert entry['status']=='complete'
    else:
        entry=dict(name=name,threshold=threshold,backend=backend,threads=n,affinity=cpus,mode=mode,shape=shape,pairs=pairs,rdkit_seconds=parse,graph_seconds=prep,seconds=[],nvml=[],status='running')
        for trial in range(3):
            attempt.update(phase='timed_call',trial=trial+1,updated_epoch=time.time());write(attempt_path,attempt)
            if count_during_call:
                from profile_hooks import sweep_counters
                close_counts=sweep_counters(lambda cs:write(D/(namekey+'__progress.json'),dict(trial=trial+1,epoch=time.time(),counts=cs)))
            with mon.sample() as nv:
                c0=cpu_ticks();t=perf_counter();data=call(a,b);elapsed=perf_counter()-t
                nv['cpu_ticks_on_affinity']=cpu_check(c0,cpu_ticks(),cpus)
            if count_during_call:
                counts=close_counts()
                entry['counter_protocol']='monkeypatched terminal verify and actual scipy.milp in timed call'
                entry.setdefault('counters_per_trial',[]).append(counts)
            ids,scores,densehash=result(data)
            hx=digest(ids,scores.astype('<f8'))
            if trial:assert entry['hit_sha256']==hx and entry['dense_sha256']==densehash
            else:
                if name in SUB:
                    ar={'keys':ids,'hit_scores':scores}
                    if mode=='dense':ar.update(score=data['score'],exact=data['exact'])
                    np.savez_compressed(D/(namekey+'.npz'),**ar)
            entry.update(hit_sha256=hx,dense_sha256=densehash,hits=len(ids),hit_rate=len(ids)/pairs)
            entry['seconds'].append(elapsed);entry['nvml'].append(nv)
            assert not nv['foreign_pids'] and not nv['nvml_errors'],'unverified exclusivity'
            write(path,entry)
            if entry['seconds'][0]>=30:break
        entry.update(status='complete',median_seconds=statistics.median(entry['seconds']))
        entry['pairs_per_s']=pairs/entry['median_seconds']
        write(path,entry)
    if count_during_call:
        cs=entry['counters_per_trial']
        signature=lambda x:(x.get('highs_milp.calls',0),x.get('verify_768.survivors',0))
        assert all(signature(x)==signature(cs[0]) for x in cs)
        measured=cs[-1]
        write(D/(namekey+'__profile.json'),dict(protocol='in_timed_call_counters',stage_counts_times=measured,wall_seconds=entry['seconds'][-1],validated=True,highs_milp_calls=signature(measured)[0],pdhg_survivors_after_pass3=signature(measured)[1]))
    elif profile:
        attempt.update(phase='separate_profile',updated_epoch=time.time());write(attempt_path,attempt)
        from profile_hooks import install
        close=install()
        t=perf_counter()
        try:pr=call(a,b)
        finally:st=close()
        sec=perf_counter()-t
        ids,scores,dh=result(pr)
        assert digest(ids,scores.astype('<f8'))==entry['hit_sha256'] and dh==entry['dense_sha256']
        write(D/(namekey+'__profile.json'),dict(stage_counts_times=st,wall_seconds=sec,validated=True,highs_milp_calls=int(st.get('highs_milp.calls',0)),pdhg_survivors_after_pass3=int(st.get('verify_768.survivors',0))))
    attempt.update(phase='finished',updated_epoch=time.time());write(attempt_path,attempt)
if __name__=='__main__':
    marker=Path('.priority_completed')/('_'.join(sys.argv[1:])+'.ok')
    if marker.exists() and len(sys.argv)==7:
        print('Previously completed by the serial priority queue',marker)
    elif sys.argv[1]=='inspect':inspect()
    else:benchmark(sys.argv[1],float(sys.argv[2]),sys.argv[3],int(sys.argv[4]),sys.argv[5],int(sys.argv[6]))
