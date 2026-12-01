#!/usr/bin/env python3
"""Validate sampled bands under identical inputs across physical CPUs in live XLSDFT."""
import argparse,collections,hashlib,json,math,os,re,subprocess,time
from pathlib import Path
from trace_validation import band_trace_issue

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--cores',required=True,help='ordered, comma-separated CPU IDs')
p.add_argument('--case',type=Path,default=Path(__file__).resolve().parent/'case-displaced')
p.add_argument('--out',type=Path,required=True)
p.add_argument('--rounds',type=int,default=2)
p.add_argument('--timeout',type=int,default=900)
a=p.parse_args()
cpus=list(map(int,a.cores.split(',')))
if len(cpus)<2 or len(set(cpus))!=len(cpus) or not set(cpus)<=os.sched_getaffinity(0) or min(a.timeout,a.rounds)<1:
    p.error('select at least two distinct online CPUs and a positive timeout and round count')
root=Path(__file__).resolve().parents[1]
exe=root/'xlsdft-recheck'; src=a.case.resolve(); out=a.out.resolve()
out.mkdir(parents=True,exist_ok=False)
digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
meta=dict(binary_sha256=digest(exe),inputs={f.name:digest(f) for f in src.glob('Si.*')},cpus=cpus)
(out/'environment.json').write_text(json.dumps(meta,indent=2))
text=(src/'Si.inpt').read_text()
tol=float(re.search(r'(?m)^TOL_SCF:\s*(\S+)',text)[1])
maxit=int(re.search(r'(?m)^MAXIT_SCF:\s*(\d+)',text)[1])
number=r'[+-]?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?'
records=[]
for k,places in enumerate([[cpus[0]]]+[cpus if i%2==0 else cpus[::-1] for i in range(a.rounds)]):
    d=out/f'{k:02d}';d.mkdir()
    for f in src.glob('Si.*'):(d/f.name).symlink_to(f)
    env=dict(os.environ,OMP_NUM_THREADS=str(len(places)),OMP_THREAD_LIMIT=str(len(places)),OPENBLAS_NUM_THREADS=str(len(places)),
             OMP_DYNAMIC='FALSE',OMP_PROC_BIND='close',OMP_PLACES=','.join('{%d}'%v for v in places),
             OMPI_MCA_pml='ob1',OMPI_MCA_btl='self,vader',XLSDFT_BAND_RECHECK_DIR=str(d),XLSDFT_SDC_TRACE=str(d))
    cmd=['timeout','-k','10',str(a.timeout),'mpirun','--bind-to','none','-np','1','taskset','-c',','.join(map(str,places)),str(exe),'-name','Si']
    t=time.monotonic()
    with (d/'run.log').open('w') as log:
        rc=subprocess.run(cmd,cwd=d,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT).returncode
    text=(d/'run.log').read_text(errors='replace')
    trace=d/'rank0-bands.tsv'; rows=[r.split('\t') for r in trace.read_text().splitlines()] if trace.is_file() else []
    numeric_trace=d/'rank0.tsv'
    numeric=[r.split('\t') for r in numeric_trace.read_text().splitlines()] if numeric_trace.exists() else []
    issue=band_trace_issue(rows,numeric,len(places))
    parsed=[r for r in rows if len(r)>=9 and all(v.isdigit() for v in r[:8])]
    status=collections.Counter(r[8] for r in parsed)
    expected='CROSS_CPU_MATCH' if len(places)>1 else 'SAME_CPU_MATCH'
    energy=re.findall(r'^Etot\s*=\s*('+number+')',text,re.M)
    errs=re.findall(r'iteration: (\d+), scf error = ('+number+')',text)
    placement=all(int(r[2]) in places and int(r[4]) in places for r in parsed)
    observed=sorted({int(r[i]) for r in parsed for i in [2,4]})
    valid=bool(not issue and len(parsed)==len(rows) and all(len(r)==7 and r[5]=='0' for r in numeric) and rc==0 and 'The program took' in text and placement and observed==sorted(places) and rows and
               set(status)=={expected} and errs and energy and math.isfinite(float(energy[-1])) and
               (float(errs[-1][1])<=tol or (maxit==1 and len(errs)==1)))
    records.append(dict(cpus=places,observed=observed,trace_issue=issue,rc=rc,valid=valid,seconds=round(time.monotonic()-t,3),
                        status=dict(status),values=sum(int(r[6]) for r in parsed),last_scf=errs[-1] if errs else None,
                        total_energy=float(energy[-1]) if energy else None,
                        pairs=dict(collections.Counter(r[2]+'>'+r[4] for r in parsed))))
    (out/'summary.json').write_text(json.dumps(records,indent=2))
    print(k,valid,dict(status),flush=True)
raise SystemExit(0 if all(record['valid'] for record in records) else 1)

