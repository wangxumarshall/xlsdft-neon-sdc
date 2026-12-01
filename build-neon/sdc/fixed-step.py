#!/usr/bin/env python3
"""Compare fixed-iteration production-width XLSDFT arrays with two controls bracketing target replays."""
import argparse, hashlib, json, math, os, re, resource, subprocess, time
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--control',type=int,required=True)
p.add_argument('--targets',required=True)
p.add_argument('--case',type=Path,default=Path(__file__).resolve().parent/'case640')
p.add_argument('--out',type=Path,required=True)
p.add_argument('--timeout',type=int,default=1200)
args=p.parse_args()
targets=[int(x) for x in args.targets.split(',')]
cpus=[args.control,*targets,*reversed(targets),args.control]
if not set(cpus)<=os.sched_getaffinity(0) or args.control in targets or len(targets)!=len(set(targets)):
    p.error('select distinct, available target CPUs and a separate control')
root=Path(__file__).resolve().parents[1]
exe=root/'xlsdft'; case=args.case.resolve(); out=args.out.resolve()
out.mkdir(parents=True,exist_ok=False)
def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
meta=dict(binary=sha(exe),inputs={f.name:sha(f) for f in case.glob('Si.*')},sequence=cpus)
(out/'environment.json').write_text(json.dumps(meta,indent=2))
def memory_limit(): resource.setrlimit(resource.RLIMIT_AS,(14*1024**3,14*1024**3))
def run(index,cpu,dump=None):
    directory=out/f'{index}-cpu{cpu}';directory.mkdir()
    for f in case.glob('Si.*'): (directory/f.name).symlink_to(f)
    env=dict(os.environ,OMP_NUM_THREADS='1',OMP_THREAD_LIMIT='1',OPENBLAS_NUM_THREADS='1',
             OMP_DYNAMIC='FALSE',OMP_PLACES='{%d}'%cpu,OMP_PROC_BIND='true',
             OMPI_MCA_pml='ob1',OMPI_MCA_btl='self,vader',XLSDFT_SDC_TRACE=str(directory))
    if dump is not None: env['XLSDFT_SDC_DUMP']=str(dump)
    cmd=['timeout','-k','10',str(args.timeout),'mpirun','--bind-to','none','-np','1',
         'taskset','-c',str(cpu),str(exe),'-name','Si']
    t=time.monotonic()
    with (directory/'run.log').open('w') as log:
        rc=subprocess.run(cmd,env=env,cwd=directory,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                          preexec_fn=memory_limit).returncode
    trace=directory/'rank0.tsv'
    rows=[r.split('\t') for r in trace.read_text().splitlines()] if trace.exists() else []
    text=(directory/'run.log').read_text(errors='replace')
    energy=re.findall(r'^Etot\s*=\s*(\S+)',text,re.M)
    iterations=re.findall(r'iteration:\s*(\d+), scf error = ([+-]?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?)',text)
    valid=(len(iterations)==1 and iterations[0][0]=='1' and rc==0 and 'The program took' in text and bool(energy) and math.isfinite(float(energy[-1]))
           and bool(rows) and all(len(r)==7 and int(r[4])==cpu and int(r[5])==0 for r in rows)
           and {r[1] for r in rows}=={'filtered-waves','eigenvalues','density'})
    signature=[r[:4]+r[5:] for r in rows]
    return dict(cpu=cpu,rc=rc,valid=bool(valid),seconds=round(time.monotonic()-t,3),signature=signature,
                energy=float(energy[-1]) if energy else None, iterations=iterations)
records=[];first_diff=None
for i,cpu in enumerate(cpus):
    rec=run(i,cpu,first_diff)
    if i and records[0]['valid'] and rec['valid']:
        a,b=records[0]['signature'],rec['signature']
        first=next((j for j in range(min(len(a),len(b))) if a[j]!=b[j]),None)
        if first is None and len(a)!=len(b):first=min(len(a),len(b))
        rec['energy_equal']=(rec['energy']==records[0]['energy'])
        rec['first_difference']=first
        if first is not None and first_diff is None:first_diff=first
    records.append(rec)
    (out/'summary.json').write_text(json.dumps(records,indent=2))
    print('cpu',cpu,'valid',rec['valid'],'seconds',rec['seconds'],'first_difference',rec.get('first_difference'),flush=True)
    if not rec['valid']: break

