import csv, hashlib, json, time, sys, re
from pathlib import Path
from collections import Counter
import numpy as np
from rdkit import Chem, RDLogger, DataStructs, rdBase
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
ROOT=Path(__file__).resolve().parent
src=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__import__('simms.utils',fromlist=['download']).download('GNPS-random-10k.mgf'))
msg=Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'inputs/MassSpecGym.tsv'
def sha(p):
    return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
hf_path=ROOT/'inputs/massspecgym_headers.txt'
hf=hf_path.read_text() if hf_path.exists() else ''
if hf:
    assert sha(msg)==re.search('(?im)^x-linked-etag: "(.*?)"',hf)[1]
    assert msg.stat().st_size==int(re.search(r'(?im)^x-linked-size: (\d+)',hf)[1])
RDLogger.DisableLog('rdApp.*')
rng=lambda:np.random.default_rng(4060)
def perm(seq):
    return [seq[i] for i in rng().permutation(len(seq))]
def out(p,obj):
    (ROOT/'manifests'/p).write_text(json.dumps(obj,separators=(',',':'))+'\n')
def record(mol,source,tag,field,raw):
    topo=Chem.Mol(mol)
    Chem.RemoveStereochemistry(topo)
    return dict(source=source,id=tag,field=field,raw=raw,key=Chem.MolToSmiles(topo,allBondsExplicit=True),heavy=mol.GetNumHeavyAtoms(),atoms=mol.GetNumAtoms(),formula=CalcMolFormula(topo))
t=time.perf_counter()
rows=[dict(l.split('=',1) for l in b.strip().splitlines() if '=' in l) for b in src.read_text().split('END IONS') if b.strip()]
gnps={};tokens=set()
for k in rng().permutation(len(rows)):
    r=rows[k]
    for field,parse in [('SMILES',Chem.MolFromSmiles),('INCHI',Chem.MolFromInchi)]:
        raw=r.get(field,'').strip('" ')
        if not raw or raw.upper() in ('N/A','NA','NONE'):continue
        if (field,raw) in tokens:break
        mol=parse(raw)
        if mol and mol.GetNumAtoms():
            tokens.add((field,raw))
            v=record(mol,'GNPS',int(k),field,raw)
            gnps.setdefault(v['key'],v)
            break
gtime=time.perf_counter()-t
g=list(gnps.values())
oldok=None
t=time.perf_counter()
gym={};seen=set()
with msg.open() as fh:
    for i,r in enumerate(csv.DictReader(fh,delimiter='\t')):
        raw=r['smiles']
        if raw in seen: continue
        seen.add(raw)
        mol=Chem.MolFromSmiles(raw)
        if mol and mol.GetNumAtoms():
            v=record(mol,'MassSpecGym',r['identifier'],'SMILES',raw)
            gym.setdefault(v['key'],v)
mtime=time.perf_counter()-t
m=perm([gym[k] for k in sorted(gym)])
heavy=perm([v for _,v in sorted((gnps|gym).items()) if v['heavy']>=50])
print('unique GNPS, MSG, heavy',len(g),len(m),len(heavy),flush=True)
assert len(m)>=3163 and len(g)>=2000
# Select analogs in compact neighborhoods of small molecules. Deterministic seed centers
# are among the largest formula classes. Evaluate the realized hit rate independently.
small=[v for v in m if 12<=v['heavy']<=20 and '.' not in v['raw']]
fp=GetMorganGenerator(radius=2,fpSize=2048)
fps=[fp.GetFingerprint(Chem.MolFromSmiles(v['key'])) for v in small]
form=Counter(v['formula'] for v in small)
centers=sorted(range(len(small)),key=lambda i:-form[small[i]['formula']])[:400]
candidates=[]
for idx in centers:
    sim=np.array(DataStructs.BulkTanimotoSimilarity(fps[idx],fps))
    candidates.append((np.sort(sim)[-250],idx,sim))
used=set();selected=[]
for _,idx,sim in sorted(candidates,key=lambda v:(-v[0],v[1])):
    if idx in used:continue
    order=[int(i) for i in np.argsort(-sim,kind='stable') if i not in used][:250]
    selected.extend(small[i] for i in order)
    used.update(order)
    if len(selected)==1000:break
assert len(selected)==1000
a=perm(selected)
hsize=min(500,len(heavy)//2)
axes={'gnps_random_1m':(g[:1000],g[1000:2000]),'massspecgym_random_1m':(m[:1000],m[1000:2000]),'massspecgym_analogs':(a[:500],a[500:]),'heavy_natural_products':(heavy[:hsize],heavy[hsize:2*hsize]),'massspecgym_10m':(m[:3163],m[:3163])}
records={v['key']:v for x,y in axes.values() for v in x+y}
# Preserve source-specific input records even when topology is shared across panels.
panels={}; stats={}
for name,(x,y) in axes.items():
    symmetric=name=='massspecgym_10m'
    both=x if symmetric else x+y
    assert len({v['key'] for v in both})==len(both)
    n=np.array([v['atoms'] for v in both])
    stats[name]=dict(n_left=len(x),n_right=len(y),pair_coordinates=len(x)*len(y),distinct_molecules=len(both),median_atoms=float(np.median(n)),p95_atoms=float(np.percentile(n,95)),max_atoms=int(max(n)),gt64=int(sum(n>64)),pct_gt64=100*float(np.mean(n>64)),min_heavy=min(v['heavy'] for v in both),unique_unordered_including_diagonal=len(x)*(len(x)+1)//2 if symmetric else len(x)*len(y))
    panels[name]=dict(left=x,right=None if symmetric else y)
out('axes.json',panels)
out('panels.json',dict(seed=4060,stats=stats,rdkit=rdBase.rdkitVersion,gnps_record_order_matches_local_4060=oldok,gnps_pool=len(g),gym_pool=len(m),heavy_pool=len(heavy),gym_spectrum_rows=i+1,gnps_spectrum_rows=len(rows),gnps_rdkit_and_read_seconds=gtime,massspecgym_rdkit_and_read_seconds=mtime,gnps_sha256=sha(src),gym_sha256=sha(msg),gym_revision=re.search('(?im)^x-repo-commit: ([0-9a-f]+)',hf)[1] if hf else '018a9542',axes_sha256=sha(ROOT/'manifests/axes.json')))
print(stats,flush=True)
