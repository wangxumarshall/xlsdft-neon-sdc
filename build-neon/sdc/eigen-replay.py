#!/usr/bin/env python3
"""Recompute real XLSDFT generalized eigensystems on three CPUs and verify the saved equations on a fourth."""
import argparse,array,collections,csv,hashlib,json,math,os,re,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--cores',required=True,help='control,control,candidate,observer')
p.add_argument('--case',type=Path,default=root/'sdc/case-displaced')
p.add_argument('--program',type=Path,default=root/'xlsdft-recheck')
p.add_argument('--out',type=Path,required=True)
p.add_argument('--events',type=int,default=1)
p.add_argument('--rounds',type=int,default=16)
p.add_argument('--timeout',type=int,default=7200)
p.add_argument('--serial',action='store_true')
a=p.parse_args();cpus=list(map(int,a.cores.split(',')))
if len(cpus)!=4 or len(set(cpus))!=4 or not set(cpus)<=os.sched_getaffinity(0) or min(a.rounds,a.events,a.timeout)<1:
    p.error('four distinct available CPUs and positive limits are required')
case=a.case.resolve();exe=a.program.resolve();out=a.out.resolve()
out.mkdir(parents=True,exist_ok=False)
for name in ('Si.ion','Si.psp8'):(out/name).symlink_to(case/name)
config=re.sub(r'(?m)^MAXIT_SCF:.*','MAXIT_SCF: 1',(case/'Si.inpt').read_text())
(out/'Si.inpt').write_text(config)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
save(out/'plan.json',dict(cores=cpus,cpu_order=['control','control','candidate','observer'],rounds=a.rounds,events=a.events,
    serial=a.serial,program_sha256=sha(exe),inputs={f.name:sha(f) for f in out.glob('Si.*')}))
env=dict(os.environ,OMP_NUM_THREADS='1',OMP_THREAD_LIMIT='1',OPENBLAS_NUM_THREADS='1',OMP_PROC_BIND='FALSE',OMP_DYNAMIC='FALSE',
         OMPI_MCA_pml='ob1',OMPI_MCA_btl='self,vader',XLSDFT_EIGEN_RECHECK_DIR=str(out),
         XLSDFT_EIGEN_CPUS=a.cores,XLSDFT_EIGEN_REPEATS=str(a.rounds),XLSDFT_EIGEN_EVENTS=str(a.events),
         XLSDFT_EIGEN_SERIAL=str(int(a.serial)))
env.pop('OMP_PLACES',None)
cmd=['timeout','-k','10',str(a.timeout),'mpirun','--bind-to','none','-np','1','taskset','-c',a.cores,str(exe),'-name','Si']
with (out/'run.log').open('w') as log:
    rc=subprocess.run(cmd,cwd=out,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT).returncode
os.sched_setaffinity(0,{cpus[-1]})
def doubles(f):
    x=array.array('d');x.frombytes(f.read_bytes());return x
def residuals(event,n):
    prefix=f'eigen-{event}';base=prefix+f'-round0-cpu{cpus[0]}'
    h,s,v,u,w=[doubles(out/f'{label}.bin') for label in
               (prefix+'-input-h',prefix+'-input-s',base+'-v',base+'-u',base+'-w')]
    if [len(x) for x in (h,s,v,u,w)]!=[n*n]*4+[n]:raise ValueError('incorrect binary shape')
    grid=sorted({0,n//4,n//2,n-1})
    def elt(m,r,c):return m[min(r,c)+max(r,c)*n]
    eigen=chol=0.
    for i in grid:
        for j in grid:
            left=[elt(h,i,k)*v[k+j*n] for k in range(n)]
            right=[w[j]*elt(s,i,k)*v[k+j*n] for k in range(n)]
            e=abs(math.fsum(left)-math.fsum(right))/max(1e-300,math.fsum(map(abs,left))+math.fsum(map(abs,right)))
            eigen=max(eigen,e)
            prod=[u[k+i*n]*u[k+j*n] for k in range(min(i,j)+1)]
            c=abs(elt(s,i,j)-math.fsum(prod))/max(1e-300,abs(elt(s,i,j))+math.fsum(map(abs,prod)))
            chol=max(chol,c)
    return dict(sampled_entries=len(grid)**2,relative_eigen_residual=eigen,relative_cholesky_residual=chol)
results=[];valid=rc==0 and 'The program took' in (out/'run.log').read_text(errors='replace')
for event in range(a.events):
    f=out/f'eigen-{event}.tsv'
    if not f.is_file():valid=False;continue
    with f.open() as stream:rows=list(csv.DictReader(stream,delimiter='\t'))
    if not rows:valid=False;continue
    n=int(rows[0]['nstate']);states=collections.Counter(r['check'] for r in rows)
    solve=residuals(event,n)
    mapping=all([int(r[k]) for k in ('control0','control1','candidate','observer')]==cpus and int(r['iteration'])==i for i,r in enumerate(rows))
    ok=(mapping and len(rows)==a.rounds and set(states)=={'MATCH'} and solve['relative_eigen_residual']<1e-9 and solve['relative_cholesky_residual']<1e-9)
    valid &= ok
    results.append(dict(event=event,nstate=n,rounds=len(rows),mapping=mapping,states=dict(states),algebra=solve,valid=ok,
                        findings=[r for r in rows if r['check']!='MATCH'][:6]))
r=dict(valid=bool(valid),rc=rc,events=results,program=sha(exe))
save(out/'result.json',r);print(json.dumps(r),flush=True);raise SystemExit(0 if valid else 1)
