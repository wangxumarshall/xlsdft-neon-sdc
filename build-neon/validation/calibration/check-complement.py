#!/usr/bin/env python3
"""Show whether the full-array witness catches changes missed by band sampling."""
import argparse,hashlib,json,os,re,subprocess
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
p.add_argument('--fixture',type=Path,required=True)
p.add_argument('--cpu',type=int,required=True)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args();root=a.root.resolve();out=a.out.resolve();out.mkdir(exist_ok=False,parents=True)
case=root/'sdc/case-displaced'
gold=None
results=[]
for label,band,index,bit in [('stock',0,0,0),('clean',0,0,0),('primary',7,121,3),('common',0,232,0)]:
    d=out/label;d.mkdir()
    (d/'Si.inpt').write_text(re.sub(r'(?m)^MAXIT_SCF:.*','MAXIT_SCF: 1',(case/'Si.inpt').read_text()))
    for name in ('Si.ion','Si.psp8'):(d/name).symlink_to(case/name)
    env={k:v for k,v in os.environ.items() if not k.startswith('XLSDFT_CAL_')}
    env.update(OMP_NUM_THREADS='1',OMP_THREAD_LIMIT='1',OPENBLAS_NUM_THREADS='1',OMP_PROC_BIND='true',
               OMP_PLACES='{%d}'%a.cpu,OMP_DYNAMIC='FALSE',OMPI_MCA_pml='ob1',OMPI_MCA_btl='self,vader',
               XLSDFT_SDC_TRACE=str(d),XLSDFT_SDC_DUMP='0',XLSDFT_BAND_RECHECK_DIR=str(d),
               XLSDFT_CAL_MODE=label,XLSDFT_CAL_EVENT='0',XLSDFT_CAL_BAND=str(band),XLSDFT_CAL_INDEX=str(index),XLSDFT_CAL_BIT=str(bit))
    exe=root/'xlsdft-recheck' if label=='stock' else a.fixture.resolve()
    with (d/'run.log').open('w') as f:
        rc=subprocess.run(['timeout','-k','5','180','mpirun','--bind-to','none','-np','1','taskset','-c',str(a.cpu),str(exe),'-name','Si'],
                          cwd=d,env=env,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL).returncode
    raw=(d/'rank0-0.bin').read_bytes();log=(d/'run.log').read_text(errors='replace')
    head=(d/'rank0.tsv').read_text().splitlines()[0].split('\t')
    statuses=[l.split('\t')[8] for l in (d/'rank0-bands.tsv').read_text().splitlines()]
    if gold is None:gold=raw
    expected=bytearray(gold);planted=label in ('primary','common')
    offset=(band*8000+index)*8+bit//8
    if planted:expected[offset]^=1<<(bit%8)
    digest=hashlib.sha256(raw).hexdigest()
    valid=(rc==0 and 'The program took' in log and raw==bytes(expected) and head[1]=='filtered-waves' and
           head[6]==digest and int(head[4])==a.cpu and (hashlib.sha256(gold).hexdigest()!=digest)==planted and
           len(statuses)==4 and set(statuses)=={'SAME_CPU_MATCH'})
    results.append(dict(case=label,valid=valid,rc=rc,stage=head[1],event=int(head[0]),cpu=a.cpu,band=band,index=index,
                        expected_byte_offset=offset if planted else None,bit=bit,sha256=digest,band_status=statuses,
                        total_energy=re.findall(r'^Etot\s*=\s*(\S+)',log,re.M)[-1:]))
    (out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    print(label,valid,digest,flush=True)
raise SystemExit(0 if all(r['valid'] for r in results) else 1)
