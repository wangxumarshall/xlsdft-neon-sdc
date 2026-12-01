#!/usr/bin/env python3
"""Grade live eigensystem comparison against controlled one-bit output changes using a calibration-only executable."""
import argparse,csv,json,os,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
p.add_argument('--fixture',type=Path,required=True)
p.add_argument('--cores',required=True)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args();root=a.root.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
cpus=list(map(int,a.cores.split(',')))
plans=[('clean',None,0,0,False),('eigen-target-values','eigenvalues',16,0,False),
       ('eigen-target-cholesky','cholesky-upper',65,7,True),('eigen-target-vectors','eigenvectors',204,11,False),
       ('eigen-control-values','eigenvalues',31,1,True)]
results=[]
for mode,component,index,bit,serial in plans:
    d=out/mode
    env={k:v for k,v in os.environ.items() if not k.startswith('XLSDFT_CAL_')}
    env.update(XLSDFT_CAL_MODE=mode,XLSDFT_CAL_INDEX=str(index),XLSDFT_CAL_BIT=str(bit),XLSDFT_CAL_EVENT='0')
    cmd=[sys.executable,str(root/'sdc/eigen-replay.py'),'--cores',a.cores,'--case',str(root/'sdc/case-displaced'),
         '--program',str(a.fixture.resolve()),'--rounds','4','--out',str(d)]
    if serial:cmd.append('--serial')
    with (out/(mode+'.log')).open('w') as log:
        proc=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
    result=json.loads((d/'result.json').read_text())
    with (d/'eigen-0.tsv').open() as f: rows=list(csv.DictReader(f,delimiter='\t'))
    abnormal=[r for r in rows if r['check']!='MATCH']
    if component is None:valid=proc.returncode==0 and result['valid'] and len(rows)==4 and not abnormal
    else:
        control=(mode=='eigen-control-values')
        expected='CONTROL_DISAGREEMENT' if control else 'CANDIDATE_DIFFERENCE'
        valid=proc.returncode==1 and result['rc']==0 and len(rows)==4 and len(abnormal)==1
        if valid:
            r=abnormal[0]
            valid=(r['check']==expected and r['component']==component and int(r['index'])==index and int(r['iteration'])==2 and
                   int(r['expected_bits'],16)^int(r['actual_bits'],16)==1<<bit)
            suffix={'eigenvalues':'w','eigenvectors':'v','cholesky-upper':'u'}[component]
            raw=[(d/f'eigen-0-round2-cpu{cpu}-{suffix}.bin').read_bytes() for cpu in cpus[:3]]
            who=1 if control else 2
            wanted=bytearray(raw[0]);wanted[index*8+bit//8]^=1<<(bit%8)
            valid &= raw[who]==wanted and raw[3-who]==raw[0]
    results.append(dict(mode=mode,valid=bool(valid),classifier_return=proc.returncode,application_return=result['rc'],
                        findings=abnormal,algebra=result['events'][0]['algebra']))
    (out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    print(mode,valid,flush=True)
raise SystemExit(0 if all(r['valid'] for r in results) else 1)
