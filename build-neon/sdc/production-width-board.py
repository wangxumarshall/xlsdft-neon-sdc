#!/usr/bin/env python3
"""Run the four-element production-width job and keep rank-local checkpoint and memory evidence."""
import argparse, collections, json, math, os, re, signal, subprocess, time
from pathlib import Path
from trace_validation import band_trace_issue

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--out',required=True,type=Path)
p.add_argument('--recheck',action='store_true',help='use xlsdft-recheck and compare the same bands on independent cores')
p.add_argument('--historical-window',action='store_true',
               help='run the displaced 32-Si input with four initial filters and up to three SCF steps')
p.add_argument('--timeout',type=int,default=1800)
args=p.parse_args()
root=Path(__file__).resolve().parents[1]
out=args.out.resolve()
out.mkdir(parents=True,exist_ok=False)
case=root/'sdc'/('case640-displaced' if args.historical_window else 'case640-mpi4')
for f in case.glob('Si.*'):
    (out/f.name).symlink_to(f)
def available_gib():
    text=Path('/proc/meminfo').read_text()
    return int(re.search(r'^MemAvailable:\s+(\d+)',text,re.M)[1])/1048576.
before=available_gib()
if before<16: raise SystemExit('Less than 16 GiB available for the four-rank production-width job')
env=dict(os.environ,XLSDFT_SDC_TRACE=str(out))
command=['python3',str(root/'sdc/monitor-job.py'),str(out),'Si']
if args.recheck:
    env['XLSDFT_BAND_RECHECK_DIR']=str(out)
    command.extend(['--program',str(root/'xlsdft-recheck')])
with (out/'monitor.log').open('w') as log:
    proc=subprocess.Popen(command,env=env,
                          stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    start=time.monotonic();minimum=before;reason=None
    while proc.poll() is None:
        available=available_gib();minimum=min(minimum,available)
        if available<5 or time.monotonic()-start>args.timeout:
            reason='low-memory reserve' if available<5 else 'time limit'
            os.killpg(proc.pid,signal.SIGTERM)
            try: proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            break
        time.sleep(1)
files=sorted(f for f in out.glob('rank*.tsv') if f.stem[4:].isdigit())
counts={};nonfinite=0
for trace in files:
    rows=[l.split('\t') for l in trace.read_text().splitlines()]
    counts[trace.name]=len(rows)
    nonfinite+=sum(int(r[5]) for r in rows if len(r)==7)
text=(out/'run.log').read_text(errors='replace') if (out/'run.log').exists() else ''
energy=re.findall(r'^Etot\s*=\s*(\S+)',text,re.M)
result=dict(rc=proc.returncode,stop_reason=reason,before_available_gib=before,min_available_gib=minimum,
            seconds=round(time.monotonic()-start,2),events_per_rank=counts,nonfinite=nonfinite,
            total_energy=float(energy[-1]) if energy else None,normal_exit='The program took' in text)
if args.recheck:
    band_counts=collections.Counter();pairs=collections.Counter();value_count=0
    band_files=sorted(out.glob('rank*-bands.tsv'))
    issues={}
    topology={int(rank):int(workers) for rank,workers in re.findall(r'rank=(\d+)\s+node\d+\s+threads=(\d+)',text)}
    for f in band_files:
        rank=int(f.name.split('-')[0][4:])
        trace=out/f'rank{rank}.tsv'
        numeric=[r.split('\t') for r in trace.read_text().splitlines()] if trace.exists() else []
        rows=[r.split('\t') for r in f.read_text().splitlines()]
        issue=band_trace_issue(rows,numeric,topology.get(rank,0))
        if issue:issues[str(rank)]=issue
        for row in rows:
            if len(row)<9 or not row[6].isdigit():continue
            band_counts[row[8]]+=1
            pairs[row[2]+'>'+row[4]]+=1
            value_count+=int(row[6])
    result.update(band_status=dict(band_counts),band_pairs=dict(pairs),sampled_values=value_count,
                  verifying_ranks=len(band_files),band_trace_issues=issues)
steps=re.findall(r'^iteration:\s+(\d+), scf error = ([+\-\d.eE]+)\.$',text,re.M)
steps=[(int(i),float(value)) for i,value in steps]
config=(case/'Si.inpt').read_text()
def value(name):
    return re.search(r'^'+name+r':\s*(\S+)',config,re.M)[1]
step_count=len(steps)
expected_events=2*(int(value('RHO_TRIGGER'))+step_count-1)+step_count
complete=(step_count>0 and [i for i,_ in steps]==list(range(1,step_count+1)) and
          all(math.isfinite(v) for _,v in steps) and
          (step_count==int(value('MAXIT_SCF')) or steps[-1][1]<=float(value('TOL_SCF'))))
result.update(case=case.name,scf=steps,expected_events_per_rank=expected_events)
valid=(complete and proc.returncode==0 and reason is None and result['normal_exit'] and nonfinite==0 and
       len(counts)==4 and set(counts.values())=={expected_events} and result['total_energy'] is not None and
       math.isfinite(result['total_energy']))
if args.recheck:
    valid=valid and not issues and len(band_files)==4 and set(band_counts)=={'CROSS_CPU_MATCH'}
result['valid']=valid
(out/'result.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result),flush=True)
raise SystemExit(0 if valid else 1)
