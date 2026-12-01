#!/usr/bin/env python3
"""Keep an OpenMP placement constant except for one worker and retain paired SCF evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--fixed', required=True, help='ordered CPU IDs for the unchanged OpenMP workers')
p.add_argument('--control', required=True, type=int)
p.add_argument('--targets', required=True)
p.add_argument('--case', type=Path, default=Path(__file__).resolve().parent/'case')
p.add_argument('--out', required=True, type=Path)
p.add_argument('--rounds', type=int, default=2)
a = p.parse_args()
fixed = list(map(int, a.fixed.split(',')))
targets = list(map(int, a.targets.split(',')))
cpus = fixed + [a.control] + targets
if (len(set(cpus)) != len(cpus) or not set(cpus) <= os.sched_getaffinity(0) or a.rounds < 1):
    p.error('select distinct online allowed CPUs and at least one round')
root = Path(__file__).resolve().parents[1]
out = a.out.resolve()
out.mkdir(parents=True, exist_ok=False)
case = a.case.resolve()
tolerance = float(re.search(r'(?m)^TOL_SCF:\s*(\S+)', (case/'Si.inpt').read_text())[1])
number = r'[+-]?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?'
records = []
def run(cpu):
    cores = fixed + [cpu]
    d = out/f'{len(records):03d}-cpu{cpu}'
    d.mkdir()
    for file in case.glob('Si.*'):
        (d/file.name).symlink_to(file)
    env = dict(os.environ, OMP_NUM_THREADS=str(len(cores)), OMP_THREAD_LIMIT=str(len(cores)),
               OMP_PROC_BIND='close', OMP_PLACES=','.join('{%d}' % c for c in cores),
               OMP_DYNAMIC='FALSE', OPENBLAS_NUM_THREADS=str(len(cores)),
               OMP_DISPLAY_AFFINITY='TRUE', OMP_AFFINITY_FORMAT='XLSDFT_OMP thread=%n cpu=%A',
               OMPI_MCA_pml='ob1', OMPI_MCA_btl='self,vader', XLSDFT_SDC_TRACE=str(d))
    cmd = ['timeout', '-k', '10', '240', 'mpirun', '--bind-to', 'none', '-np', '1',
           'taskset', '-c', ','.join(map(str, cores)), str(root/'xlsdft'), '-name', 'Si']
    with (d/'run.log').open('w') as f:
        rc = subprocess.run(cmd, cwd=d, env=env, stdin=subprocess.DEVNULL, stdout=f,
                            stderr=subprocess.STDOUT).returncode
    log = (d/'run.log').read_text(errors='replace')
    places = {int(i):int(j) for i,j in re.findall(r'XLSDFT_OMP thread=(\d+) cpu=(\d+)\b', log)}
    trace = (d/'rank0.tsv')
    rows = [r.split('\t') for r in trace.read_text().splitlines()] if trace.is_file() else []
    residuals = re.findall(r'scf error = ('+number+')', log)
    energies = re.findall(r'^Etot\s*=\s*('+number+')', log, re.M)
    ok = (rc == 0 and 'The program took' in log and places == dict(enumerate(cores)) and
          bool(rows) and all(len(row)==7 and int(row[5])==0 for row in rows) and
          bool(energies and residuals) and float(residuals[-1]) <= tolerance)
    sig = [row[:4]+row[5:] for row in rows]
    ref = records[0]['signature'] if records else sig
    first = next((i for i,(x,y) in enumerate(zip(ref,sig)) if x!=y),None)
    if first is None and len(sig)!=len(ref): first=min(len(ref),len(sig))
    record = dict(slot_cpu=cpu, observed=places, rc=rc, valid=bool(ok), events=len(sig),
                  energy=float(energies[-1]) if energies else None,
                  residual=float(residuals[-1]) if residuals else None,
                  first_different=first, signature=sig,
                  sha256=hashlib.sha256(json.dumps(sig,separators=(',',':')).encode()).hexdigest())
    records.append(record)
    summary = [{k:v for k,v in item.items() if k!='signature'} for item in records]
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(d.name, 'valid', bool(ok), 'first difference', first, flush=True)
run(a.control)
run(a.control)
for epoch in range(a.rounds):
    for target in (targets if epoch%2==0 else targets[::-1]):
        for cpu in (a.control, target, target, a.control): run(cpu)

