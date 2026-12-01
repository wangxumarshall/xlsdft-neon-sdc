#!/usr/bin/env python3
"""Exercise replay.py end-to-end on trace witnesses with a known, target-only change."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--fixture',type=Path,required=True)
p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
p.add_argument('--out',type=Path,required=True)
p.add_argument('--cores',required=True,help='control,control,target')
a=p.parse_args();root=a.root.resolve();out=a.out.resolve()
cpus=list(map(int,a.cores.split(',')))
if len(cpus)!=3 or len(set(cpus))!=3 or not set(cpus)<=os.sched_getaffinity(0):p.error('three distinct available CPUs required')
out.mkdir(exist_ok=False,parents=True)
tool=out/'tool'; scripts=tool/'sdc';scripts.mkdir(parents=True)
for f in ('replay.py','trace_validation.py'):shutil.copyfile(root/'sdc'/f,scripts/f)
(tool/'xlsdft').symlink_to(a.fixture.resolve())
plans=[('wave-bit',0,'filtered-waves',255999,0),('eigen-bit',1,'eigenvalues',13,11),
       ('density-bit',8,'density',3127,24),('density-nan',8,'density',333,0)]
(out/'plan.json').write_text(json.dumps(dict(plans=plans,cores=cpus,
    fixture_sha256=hashlib.sha256(a.fixture.read_bytes()).hexdigest()),indent=2))
results=[]
for label,event,stage,index,bit in plans:
    d=out/label
    env={k:v for k,v in os.environ.items() if not k.startswith('XLSDFT_CAL_')}
    env.update(XLSDFT_CAL_EVENT=str(event),XLSDFT_CAL_CPU=str(cpus[2]),XLSDFT_CAL_BIT=str(bit),
               XLSDFT_CAL_INDEX=str(index),XLSDFT_CAL_MODE='witness-nan' if label=='density-nan' else 'witness')
    with (out/(label+'.log')).open('w') as log:
        proc=subprocess.run([sys.executable,'-u',str(scripts/'replay.py'),'--controls',','.join(map(str,cpus[:2])),
              '--targets',str(cpus[2]),'--timeout','300','--case',str(root/'sdc/case'),'--out',str(d)],env=env,
              stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    ss=json.loads((d/'summary.json').read_text());records=ss['trials'];control=[r for r in records if r['cpu']!=cpus[2]]
    targets=[r for r in records if r['cpu']==cpus[2]]
    is_nan=label=='density-nan'
    valid=proc.returncode==0 and len(targets)==(3 if is_nan else 5) and all(r['status']=='MATCH' for r in control)
    ground=None
    if is_nan:
        valid &= all(r['status']=='NONFINITE' and int((d/r['label']/'rank0.tsv').read_text().splitlines()[event].split('\t')[5])==1 for r in targets)
    else:
        valid &= all(r['status']=='MISMATCH' and r['first_different_event']==event and r['observed'][1]==stage for r in targets)
        file=d/f'first-difference-cpu{cpus[2]}-event{event}.json'
        if file.exists():
            ground=json.loads(file.read_text())
            x=int.from_bytes(bytes.fromhex(ground['reference_bytes']),'little')
            y=int.from_bytes(bytes.fromhex(ground['observed_bytes']),'little')
            valid &= ground['index']==index and x^y==1<<bit
            # Independently rehash the raw confirmation arrays and compare every byte.
            dumps=[(r,(d/r['label']/f'rank0-{event}.bin').read_bytes()) for r in records if r['label'].startswith('confirm-')]
            reference=next(b for r,b in dumps if r['cpu']!=cpus[2])
            expected=bytearray(reference);expected[index*8+bit//8]^=1<<(bit%8)
            for r,b in dumps:
                correct=bytes(expected) if r['cpu']==cpus[2] else reference
                digest=(d/r['label']/'rank0.tsv').read_text().splitlines()[event].split('\t')[6]
                valid &= b==correct and hashlib.sha256(b).hexdigest()==digest
        else:valid=False
    energies={r['Etot'] for r in records}
    valid &= len(energies)==1 and all(r['rc']==0 for r in records)
    results.append(dict(name=label,valid=bool(valid),stage=stage,event=event,index=index,bit=bit,
                        controls=len(control),targets=len(targets),counts=ss['counts'],raw_first_difference=ground,
                        energies=sorted(energies)))
    (out/'results.json').write_text(json.dumps(results,indent=2))
    print(label,bool(valid),ss['counts'],flush=True)
raise SystemExit(0 if all(r['valid'] for r in results) else 1)
