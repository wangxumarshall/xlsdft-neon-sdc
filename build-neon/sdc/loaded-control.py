#!/usr/bin/env python3
"""Compare a candidate with same-NUMA controls under background load supplied exclusively by XLSDFT."""
import argparse
import collections
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--controls',required=True,help='two control CPUs')
p.add_argument('--candidate',type=int,required=True)
p.add_argument('--extra',type=int,required=True,help='fourth CPU for the cross-core band test')
p.add_argument('--case',type=Path,default=root/'sdc/case-displaced')
p.add_argument('--background-case',type=Path,default=root/'sdc/case640')
p.add_argument('--group-size',type=int,default=8)
p.add_argument('--eigen-program',type=Path,help='run the three-CPU live eigensolve comparison with this clean diagnostic XLSDFT executable')
p.add_argument('--eigen-rounds',type=int,default=2000,help='number of 640-state matrix repeats per CPU')
p.add_argument('--width-only',action='store_true',help='run the 640-state single-core control/target/target/control sequence under load')
p.add_argument('--rounds',type=int,default=128)
p.add_argument('--timeout',type=int,default=7200,help='total wall time in seconds')
p.add_argument('--out',type=Path,required=True)
a=p.parse_args();out=a.out.resolve()
controls=list(map(int,a.controls.split(',')))
foreground=controls+[a.candidate,a.extra]
allowed=set(os.sched_getaffinity(0))
if a.width_only and a.eigen_program:p.error('select one foreground protocol')
if len(controls)!=2 or len(set(foreground))!=4 or not set(foreground)<=allowed or min(a.rounds,a.group_size,a.timeout,a.eigen_rounds)<1:
    p.error('require two controls, four distinct available CPUs and positive limits')
def expand(s):
    ids=set()
    for x in s.strip().split(','):
        values=list(map(int,x.split('-')));ids.update(range(values[0],values[-1]+1))
    return ids
def available():
    data=Path('/proc/meminfo').read_text()
    return int(re.search(r'^MemAvailable:\s+(\d+)',data,re.M)[1])/1048576.
def save(path,value):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)
groups=[]
for node in sorted(Path('/sys/devices/system/node').glob('node[0-9]*'),key=lambda f:int(f.name[4:])):
    cpus=sorted((expand((node/'cpulist').read_text()) & allowed)-set(foreground))
    groups.extend(cpus[i:i+a.group_size] for i in range(0,len(cpus),a.group_size))
if not groups or available()<4*len(groups)+8:
    p.error('insufficient memory for four GiB per independent background calculation plus eight GiB reserve')
out.mkdir(parents=True,exist_ok=False);bg=out/'background';bg.mkdir()
exe=root/'xlsdft';start=time.monotonic();children={};front=None;cycles=collections.Counter();background_done=collections.Counter()
def shutdown(proc):
    if proc is None:return
    try:os.killpg(proc.pid,signal.SIGTERM)
    except ProcessLookupError:return
    try:proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        proc.wait()
def interrupted(*_):raise KeyboardInterrupt
signal.signal(signal.SIGTERM,interrupted)
def run_child(cmd,d,log,env):
    with log.open('w') as f:
        return subprocess.Popen(cmd,cwd=d,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
def launch(i):
    group=groups[i];d=bg/f'g{i:02d}'
    if not d.exists():
        d.mkdir()
        inp=(a.background_case/'Si.inpt').read_text()
        for key,value in [('MAXIT_SCF',3),('RHO_TRIGGER',4)]:inp=re.sub(r'^'+key+':.*',key+': '+str(value),inp,flags=re.M)
        (d/'Si.inpt').write_text(inp)
        for n in ('Si.ion','Si.psp8'):(d/n).symlink_to((a.background_case/n).resolve())
    env={k:v for k,v in os.environ.items() if k not in ('XLSDFT_SDC_TRACE','XLSDFT_SDC_DUMP','XLSDFT_BAND_RECHECK_DIR')}
    env.update(OMP_NUM_THREADS=str(len(group)),OMP_THREAD_LIMIT=str(len(group)),OPENBLAS_NUM_THREADS=str(len(group)),
               OMP_PLACES=','.join('{%d}'%c for c in group),OMP_PROC_BIND='close',OMP_DYNAMIC='FALSE',
               OMPI_MCA_pml='ob1',OMPI_MCA_btl='self,vader')
    argv=['mpirun','--bind-to','none','-np','1','taskset','-c',','.join(map(str,group)),str(exe),'-name','Si']
    children[i]=run_child(argv,d,d/f'run-{cycles[i]:03d}.log',env);cycles[i]+=1
def sample():
    ticks={};actual=set()
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if (proc/'comm').read_text().strip()!='xlsdft':continue
            if (proc/'cwd').resolve().parent!=bg:continue
            proc_total=0
            for t in (proc/'task').iterdir():
                v=(t/'stat').read_text().rsplit(')',1)[1].split()
                proc_total+=int(v[11])+int(v[12]);actual.add(int(v[36]))
            ticks[int(proc.name)]=proc_total
        except (OSError,IndexError):continue
    return ticks,actual
cpustr=','.join(map(str,controls));base=[sys.executable,'-u']
phases=[
    ('serial-controls-and-paired',base+[str(root/'sdc/replay.py'),'--controls',cpustr,'--targets',str(a.candidate),
      '--paired-rounds',str(a.rounds),'--jobs','3','--timeout','300','--case',str(a.case.resolve()),'--out',str(out/'paired')]),
    ('cross-core-bands',base+[str(root/'sdc/check-bands.py'),'--cores',','.join(map(str,(controls[0],a.candidate,controls[1],a.extra))),
      '--rounds','4','--timeout','300','--case',str(a.case.resolve()),'--out',str(out/'bands')])]
if a.width_only:
    phases=[('production-width',base+[str(root/'sdc/fixed-step.py'),'--control',str(controls[0]),'--targets',str(a.candidate),
          '--case',str(a.background_case.resolve()),'--timeout','1800','--out',str(out/'width')])]
if a.eigen_program:
    cores=','.join(map(str,(controls[0],controls[1],a.candidate,a.extra)))
    phases=[]
    for phase,case,events,rounds in [('eigen32',a.case,4,(a.eigen_rounds+3)//4),
                                    ('eigen640',a.background_case,1,a.eigen_rounds)]:
        phases.append((phase,base+[str(root/'sdc/eigen-replay.py'),'--cores',cores,'--case',str(case.resolve()),'--program',str(a.eigen_program.resolve()),
                  '--rounds',str(rounds),'--events',str(events),'--timeout',str(a.timeout),'--out',str(out/phase)]))
save(out/'plan.json',dict(foreground=foreground,groups=groups,rounds=a.rounds,binary=hashlib.sha256(exe.read_bytes()).hexdigest(),
     checked_binary=hashlib.sha256((root/'xlsdft-recheck').read_bytes()).hexdigest(),case=str(a.case.resolve()),background_case=str(a.background_case.resolve()),
     commands=phases,background_inputs={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in a.background_case.glob('Si.*')},
     foreground_inputs={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in a.case.glob('Si.*')}))
def verdict(phase):
    if phase.startswith('eigen'):
        r=json.loads((out/phase/'result.json').read_text());counts=collections.Counter()
        for event in r['events']:counts.update(event['states'])
        return dict(counts),r['valid']
    if phase=='serial-controls-and-paired':
        j=json.loads((out/'paired/summary.json').read_text());counts=j['counts']
        return counts,counts=={'MATCH':4+7+3*a.rounds}
    if phase=='cross-core-bands':
        trials=json.loads((out/'bands/summary.json').read_text())
        return dict(valid=sum(x['valid'] for x in trials),runs=len(trials)),len(trials)==5 and all(x['valid'] for x in trials)
    trials=json.loads((out/'width/summary.json').read_text())
    observed=collections.Counter('MATCH' if x['valid'] and x.get('first_difference') is None and x.get('energy_equal',True)
                                 else 'INVALID_OR_DIFFERENT' for x in trials)
    return dict(observed),observed=={'MATCH':4}
hz=os.sysconf('SC_CLK_TCK');prev={};last=time.monotonic();logfile=out/'load.csv';summaries=[];reason='complete'
try:
    for i in range(len(groups)):launch(i)
    with logfile.open('w',buffering=1) as file:
        writer=csv.writer(file);writer.writerow(['unix','phase','background_xlsdft_processes','assigned_background_cpus','background_core_equivalents','observed_cpu_count','foreground_overlap','available_gib'])
        for phase,command in [('warmup',None)]+phases:
            phase_start=time.monotonic()
            if command is not None:front=run_child(command,root,out/(phase+'.log'),os.environ.copy())
            while True:
                time.sleep(2)
                for i,proc in list(children.items()):
                    if proc.poll() is None:continue
                    if proc.returncode:raise RuntimeError(f'background group {i} exited {proc.returncode}')
                    background_done[i]+=1;launch(i)
                now=time.monotonic();ticks,actual=sample();ram=available()
                load=sum(max(0,v-prev[k]) for k,v in ticks.items() if k in prev)/hz/(now-last)
                overlap=actual & set(foreground)
                writer.writerow([round(time.time(),1),phase,len(ticks),sum(map(len,groups)),round(load,2),len(actual),','.join(map(str,sorted(overlap))),round(ram,1)])
                prev=ticks;last=now
                if overlap or ram<8 or now-start>a.timeout:raise RuntimeError('CPU overlap, memory reserve or wall-time limit')
                if command is None:
                    if now-phase_start>10 and len(ticks)==len(groups) and load>=0.5*sum(map(len,groups)):break
                    if now-phase_start>180:raise RuntimeError('XLSDFT background load did not reach half the assigned CPUs')
                elif front.poll() is not None:
                    counts,verified=verdict(phase)
                    summaries.append(dict(phase=phase,rc=front.returncode,seconds=round(now-phase_start,2),counts=counts,verified=verified))
                    front=None;break
except (KeyboardInterrupt,Exception) as exc:
    reason=str(exc) or 'interrupted'
finally:
    shutdown(front)
    for proc in children.values():shutdown(proc)
    save(out/'outcome.json',dict(reason=reason,phases=summaries,seconds=round(time.monotonic()-start,2),background_completed=background_done))
print(reason,summaries,flush=True)
raise SystemExit(0 if reason=='complete' and all(x['rc']==0 and x['verified'] for x in summaries) else 1)
