#!/usr/bin/env python3
"""Run the four-element production-width job and keep rank-local checkpoint and memory evidence."""
import argparse, json, os, re, signal, subprocess, time
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--out',required=True,type=Path)
p.add_argument('--timeout',type=int,default=1800)
args=p.parse_args()
root=Path(__file__).resolve().parents[1]
out=args.out.resolve()
out.mkdir(parents=True,exist_ok=False)
for f in (root/'sdc/case640-mpi4').glob('Si.*'):
    (out/f.name).symlink_to(f)
def available_gib():
    text=Path('/proc/meminfo').read_text()
    return int(re.search(r'^MemAvailable:\s+(\d+)',text,re.M)[1])/1048576.
before=available_gib()
if before<16: raise SystemExit('Less than 16 GiB available for the four-rank production-width job')
env=dict(os.environ,XLSDFT_SDC_TRACE=str(out))
with (out/'monitor.log').open('w') as log:
    proc=subprocess.Popen(['python3',str(root/'sdc/monitor-job.py'),str(out),'Si'],env=env,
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
files=sorted(out.glob('rank*.tsv'))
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
(out/'result.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result),flush=True)

