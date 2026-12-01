from pathlib import Path
import json,os,re,subprocess
root=Path(__file__).resolve().parents[2];case=root/'sdc/case';out=Path(__file__).resolve().parent
modes={'gmres':{'POISSON_SOLVER':'GMRES'},'aar-jacobi':{'POISSON_SOLVER':'AAR','POISSON_SOLVER_PRECOND':'JACOBI'},
'aar-dst':{'POISSON_SOLVER':'AAR','POISSON_SOLVER_PRECOND':'DST'},'aar-mg':{'POISSON_SOLVER':'AAR','POISSON_SOLVER_PRECOND':'MG'},
'boomeramg':{'POISSON_SOLVER':'HYPRE'},'mixed':{'MAXIT_SINGLE_PRECISION':'2'},'outputs':{'PRINT_ATOMS':'1','PRINT_FORCES':'1','PRINT_EIGEN':'1','PRINT_DENSITY':'1'},
'gaussian':{'ELEC_TEMP_TYPE':'GAUSSIAN'},'ks':{'XLSDFT_FLAG':'0'}}
summary={}
for name,params in modes.items():
 d=out/name;d.mkdir(exist_ok=True);s=(case/'Si.inpt').read_text()
 for k,v in params.items():
  s,n=re.subn('(?m)^'+k+':[^\n]*',k+': '+v,s)
  if not n:s+='\n'+k+': '+v+'\n'
 (d/'Si.inpt').write_text(s)
 for ext in ('ion','psp8'):
  p=d/('Si.'+ext)
  if not p.exists():p.symlink_to(case/p.name)
 env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',OMP_THREAD_LIMIT='2',OMP_PROC_BIND='true',OMP_PLACES='{4},{5}',OMPI_MCA_pml='ob1',OMPI_MCA_btl='self,vader')
 with (d/'run.log').open('w') as f:
  rc=subprocess.run(['timeout','-k','5','120','mpirun','--bind-to','none','-np','1','taskset','-c','4,5',str(root/'xlsdft'),'-name','Si'],cwd=d,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT).returncode
 s=(d/'run.log').read_text(errors='replace');energy=re.findall(r'^Etot\s*=\s*(\S+)',s,re.M);err=re.findall(r'iteration: (\d+), scf error = ([0-9.eE+-]+)',s)
 summary[name]=dict(rc=rc,Etot=energy[-1] if energy else None,last_scf=err[-1] if err else None,normal_exit='The program took' in s)
 (out/'results.json').write_text(json.dumps(summary,indent=2));print(name,summary[name],flush=True)
