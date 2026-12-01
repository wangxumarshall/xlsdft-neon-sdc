#!/usr/bin/env python3
"""Grade the isolated XLSDFT calibration fixture on known finite differences and sampling controls."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import time

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--fixture',required=True,type=Path)
p.add_argument('--root',default=Path(__file__).resolve().parents[2],type=Path)
p.add_argument('--out',required=True,type=Path)
p.add_argument('--cores',required=True,help='four ordered online CPUs')
p.add_argument('--seed',type=int,default=1201)
a=p.parse_args()
root=a.root.resolve()
exe=a.fixture.resolve()
out=a.out.resolve()
cores=[int(k) for k in a.cores.split(',')]
if len(cores)!=4 or len(set(cores))!=4 or not set(cores)<=os.sched_getaffinity(0):
    p.error('four distinct available CPUs are required')
out.mkdir(parents=True,exist_ok=False)
def save(path,v):
    path.write_text(json.dumps(v,indent=2)+'\n')
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def bits_at(path,index):
    with path.open('rb') as f:
        f.seek(index*8)
        return struct.unpack('<Q',f.read(8))[0]
# Slots, events and bit positions are prescribed before building any witness trace.
# At 32 bands and four static workers, filter event e samples e, 8+e, 16+e and 24+e.
plans=[
    ('stock-forward','stock',0,8,17,0,False,'clean'),
    ('stock-reverse','stock',0,8,17,0,True,'clean'),
    ('fixture-forward','clean',0,8,17,0,False,'clean'),
    ('fixture-reverse','clean',0,8,17,0,True,'clean'),
    ('primary-first','primary',0,8,0,0,False,'DIFFERENCE'),
    ('primary-last','primary',1,25,7999,9,True,'DIFFERENCE'),
    ('primary-middle','primary',2,18,4021,28,False,'DIFFERENCE'),
    ('checker-first','checker',0,0,0,0,True,'DIFFERENCE'),
    ('checker-last','checker',1,9,7999,12,False,'DIFFERENCE'),
    ('checker-middle','checker',3,19,3847,19,True,'DIFFERENCE'),
    ('off-sample','primary',0,7,121,3,False,'blind'),
    ('common-match','common',0,16,232,0,False,'blind'),
    ('both-nonfinite','both-nan',0,24,127,0,False,'NONFINITE'),
]
random.Random(a.seed).shuffle(plans)
save(out/'plan.json',dict(seed=a.seed,cores=cores,fixture=sha(exe),stock=sha(root/'xlsdft-recheck'),plans=plans))
records=[]
for label,mode,event,band,index,bit,reverse,expected in plans:
    d=out/label;d.mkdir()
    src=root/'sdc/case-displaced'
    config=re.sub(r'(?m)^MAXIT_SCF:.*','MAXIT_SCF: 1',(src/'Si.inpt').read_text())
    (d/'Si.inpt').write_text(config)
    for name in ('Si.ion','Si.psp8'): (d/name).symlink_to(src/name)
    order=cores[::-1] if reverse else cores
    env={k:v for k,v in os.environ.items() if not k.startswith('XLSDFT_CAL_')}
    env.update(OMP_NUM_THREADS='4',OMP_THREAD_LIMIT='4',OPENBLAS_NUM_THREADS='4',
               OMP_DYNAMIC='FALSE',OMP_PROC_BIND='close',OMP_PLACES=','.join('{%d}'%c for c in order),
               OMPI_MCA_pml='ob1',OMPI_MCA_btl='self,vader',XLSDFT_SDC_TRACE=str(d),XLSDFT_BAND_RECHECK_DIR=str(d),
               XLSDFT_CAL_MODE=mode,XLSDFT_CAL_EVENT=str(event),XLSDFT_CAL_BAND=str(band),XLSDFT_CAL_INDEX=str(index),XLSDFT_CAL_BIT=str(bit))
    cmd=['timeout','-k','5','90','mpirun','--bind-to','none','-np','1','taskset','-c',','.join(map(str,order)),
         str(root/'xlsdft-recheck' if mode=='stock' else exe),'-name','Si']
    with (d/'run.log').open('w') as f:
        rc=subprocess.run(cmd,cwd=d,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT).returncode
    log=(d/'run.log').read_text(errors='replace')
    trace=d/'rank0-bands.tsv'
    rows=[l.split('\t') for l in trace.read_text().splitlines()] if trace.is_file() else []
    findings=[r for r in rows if r[8]!='CROSS_CPU_MATCH']
    truth=d/'calibration-planted.tsv'
    line=truth.read_text().strip().split('\t') if truth.is_file() else []
    entered=(not line) if expected=='clean' else (line[:3]==list(map(str,(event,band,index))))
    result=dict(name=label,mode=mode,expected=expected,rc=rc,entered=entered,observations=dict(collections.Counter(r[8] for r in rows)),
                nonmatches=findings,normal_exit='The program took' in log,compared_bands=len(rows),raw_arrays={})
    if expected in ('clean','blind'):
        result['valid']=bool(entered and not findings and len(rows)==16 and rc==0 and result['normal_exit'])
        if expected=='blind':
            result['valid'] &= int(line[3],16)^int(line[4],16)==1<<bit
            if mode=='common':
                result['valid'] &= int(line[5],16)^int(line[6],16)==1<<bit and line[4]==line[6]
    else:
        # Original slot b//8 is recomputed by the preceding worker in cyclic order.
        primary_cpu=order[band//8];checker_cpu=order[(band//8-1)%4]
        exact=[r for r in findings if r[:6]==list(map(str,(event,band,primary_cpu,primary_cpu,checker_cpu,checker_cpu))) and r[8]==expected]
        result['valid']=bool(entered and len(exact)==1)
        if expected=='DIFFERENCE' and exact:
            r=exact[0]
            primary=d/f'rank0-event{event}-band{band}-primary.bin'
            checker=d/f'rank0-event{event}-band{band}-checker.bin'
            inp=d/f'rank0-event{event}-band{band}-input.bin'
            x,y=bits_at(primary,index),bits_at(checker,index)
            first,second=primary.read_bytes(),checker.read_bytes()
            differences=[i for i,(v,w) in enumerate(zip(first,second)) if v!=w]
            result['raw_arrays']={f.name:sha(f) for f in (primary,checker,inp)}
            result['valid'] &= (len(findings)==1 and len(rows)==16 and rc==0 and result['normal_exit'] and
                                int(r[9])==index and int(r[10],16)==x and int(r[11],16)==y and
                                x^y==1<<bit and differences==[index*8+bit//8] and len(first)==len(second)==inp.stat().st_size==64000)
    records.append(result);save(out/'results.json',records)
    print(label,result['valid'],result['observations'],flush=True)
raise SystemExit(0 if all(r['valid'] for r in records) else 1)
