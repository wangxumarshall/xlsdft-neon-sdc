#!/usr/bin/env python3
"""Replay XLSDFT one hardware core per process and retain the first differing numerical array."""
import argparse,concurrent.futures,csv,datetime,hashlib,itertools,json,math,os,platform,re,struct,subprocess,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--controls',required=True,help='two comma-separated control CPUs in the same NUMA domain as the candidate')
parser.add_argument('--targets',required=True,help='comma-separated CPU ids')
parser.add_argument('--scan',action='store_true',help='one additional run on every permitted online CPU')
parser.add_argument('--jobs',type=int,default=8);parser.add_argument('--case',type=Path,default=root/'sdc/case')
parser.add_argument('--out',required=True,type=Path)
parser.add_argument('--timeout',type=int,default=150,help='per-trial time limit in seconds')
parser.add_argument('--paired-rounds',type=int,default=0,help='additional simultaneous rounds on each control and target CPU')
a=parser.parse_args();controls=list(map(int,a.controls.split(',')));targets=list(map(int,a.targets.split(',')))
if a.paired_rounds < 0 or a.jobs < 1: parser.error('invalid round or worker count')
if a.timeout < 1: parser.error('timeout must be positive')
available=sorted(os.sched_getaffinity(0));out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
if len(set(controls))<2 or set(targets)&set(controls) or not set(controls+targets)<=set(available):parser.error('invalid controls, target or offline CPU')
case=a.case.resolve();exe=root/'xlsdft'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(path,obj):path.write_text(json.dumps(obj,indent=2,ensure_ascii=False))
def read(p):
    try:return Path(p).read_text().strip()
    except OSError:return None
def edac():return {str(p):read(p) for p in Path('/sys/devices/system/edac/mc').glob('mc[0-9]*/*_count') if p.name in ('ce_count','ue_count')}
write(out/'environment.json',dict(host=platform.node(),uname=platform.uname()._asdict(),utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    cpuinfo=read('/proc/cpuinfo').split('\n\n')[0],topology=subprocess.check_output(['lscpu','-e=CPU,NODE,SOCKET,CORE,ONLINE'],text=True),
    online=read('/sys/devices/system/cpu/online'),boot_id=read('/proc/sys/kernel/random/boot_id'),allowed=available,
    controls=controls,targets=targets,binary_sha256=digest(exe),inputs={p.name:digest(p) for p in case.glob('Si.*')},
    ldd=subprocess.check_output(['ldd',str(exe)],text=True),edac_before=edac()))
records=[]
def trial(label,cpu,dump=None):
    d=out/label;d.mkdir()
    for p in case.glob('Si.*'):(d/p.name).symlink_to(p)
    env=dict(os.environ,OMP_NUM_THREADS='1',OMP_THREAD_LIMIT='1',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',
        OMP_PLACES='{%d}'%cpu,OMP_PROC_BIND='true',OMPI_MCA_pml='ob1',OMPI_MCA_btl='self,vader',XLSDFT_SDC_TRACE=str(d))
    if dump is not None:env['XLSDFT_SDC_DUMP']=str(dump)
    cmd=['timeout','-k','10',str(a.timeout),'mpirun','--bind-to','none','-np','1','taskset','-c',str(cpu),str(exe),'-name','Si']
    t=time.monotonic();freq=f'/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq';f0=read(freq)
    with (d/'run.log').open('w') as log:rc=subprocess.run(cmd,cwd=d,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT).returncode
    result=dict(label=label,cpu=cpu,rc=rc,seconds=round(time.monotonic()-t,3),khz_before=f0,khz_after=read(freq))
    text=(d/'run.log').read_text(errors='replace')
    errs=re.findall(r'iteration:\s*\d+, scf error = ([+-]?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?)',text)
    energy=re.findall(r'^Etot\s*=\s*([-\d.eE+]+)',text,re.M)
    rows=[]; ts=d/'rank0.tsv'
    if ts.exists():rows=[l.split('\t') for l in ts.read_text().splitlines()]
    sig=[r[:4]+r[5:] for r in rows if len(r)==7]
    result.update(events=len(sig),Etot=float(energy[-1]) if energy else None,scf_error=float(errs[-1]) if errs else None,
        trace_sha256=hashlib.sha256(json.dumps(sig,separators=(',',':')).encode()).hexdigest())
    tol=float(re.search(r'(?m)^TOL_SCF:\s*(\S+)',(d/'Si.inpt').read_text())[1])
    if rc or not energy or not errs or 'The program took' not in text:result['status']='INCOMPLETE'
    elif not rows or len(sig)!=len(rows) or any(int(r[4])!=cpu for r in rows):result['status']='INVALID_TRACE_OR_AFFINITY'
    elif any(int(r[5]) for r in rows) or not math.isfinite(result['Etot']):result['status']='NONFINITE'
    elif float(errs[-1])>tol:result['status']='UNCONVERGED'
    else:result['status']='VALID'
    write(d/'result.json',result);return result,sig
def keep(pair):
    record,sig=pair;records.append(record);return sig
def save():
    write(out/'summary.json',dict(counts={s:sum(r['status']==s for r in records) for s in sorted({r['status'] for r in records})},
         unique_cpus=len({r['cpu'] for r in records}),edac_after=edac(),trials=records))
def compare(record,signature,reference):
    if record['status']=='VALID':
        different=next((i for i,(x,y) in enumerate(itertools.zip_longest(reference,signature)) if x!=y),None)
        record['status']='MATCH' if different is None else 'MISMATCH'
        record['first_different_event']=different
        if different is not None:
            record['expected']=reference[different] if different<len(reference) else None
            record['observed']=signature[different] if different<len(signature) else None
    write(out/record['label']/'result.json',record)
baseline=[trial(f'control-{i}-{c}',c) for i,c in enumerate(controls*2)]
# An incomplete control must never become the reference for a numerical mismatch.
if any(record['status']!='VALID' or not signature for record,signature in baseline):
    for record,signature in baseline:
        if record['status']=='VALID':
            record['status']='NO_VALIDATED_REFERENCE'
        keep((record,signature))
        write(out/record['label']/'result.json',record)
    save()
    raise SystemExit('Incomplete or invalid control; comparison skipped')
ref=baseline[0][1]
for rec,s in baseline:compare(rec,s,ref);keep((rec,s))
save()
if not ref or any(r['status']!='MATCH' for r in records):raise SystemExit('Unstable or invalid control; see summary.json')
order=[('cross-%d-%d'%(i,c),c) for i,c in enumerate(targets+controls+list(reversed(targets))+list(reversed(controls))+targets)]
for label,c in order:
    rec,s=trial(label,c);compare(rec,s,ref);keep((rec,s));save()
if a.paired_rounds:
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(a.jobs,len(controls+targets))) as ex:
        for i in range(a.paired_rounds):
            wave=[ex.submit(trial,f'paired-{i:03d}-cpu{cpu}',cpu) for cpu in controls+targets]
            for future in concurrent.futures.as_completed(wave):
                record,signature=future.result()
                compare(record,signature,ref)
                keep((record,signature))
            save()
if a.scan:
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as pool:
        futures=[pool.submit(trial,'scan-%d'%c,c) for c in available]
        for future in concurrent.futures.as_completed(futures):
            rec,s=future.result();compare(rec,s,ref);keep((rec,s));save()
for c,event in sorted({(r['cpu'],r['first_different_event']) for r in records if r['status']=='MISMATCH'}):
    confirm=[]
    for i,k in enumerate([controls[0],c,c,controls[1]]):
        rec,s=trial(f'confirm-{c}-{event}-{i}',k,event);compare(rec,s,ref);keep((rec,s));confirm.append(rec)
    files=[out/r['label']/f'rank0-{event}.bin' for r in confirm]
    if all(p.exists() for p in files):
        aa,bb=files[0].read_bytes(),files[1].read_bytes()
        width=int(ref[event][2]) if event<len(ref) else 0
        if width in (4,8) and len(aa)==len(bb):
            for ix in range(0,len(aa),width):
                x,y=aa[ix:ix+width],bb[ix:ix+width]
                if x!=y:
                    write(out/f'first-difference-cpu{c}-event{event}.json',dict(index=ix//width,reference_bytes=x.hex(),observed_bytes=y.hex(),
                        reference_value=struct.unpack('<d' if width==8 else '<f',x)[0],observed_value=struct.unpack('<d' if width==8 else '<f',y)[0]));break
save();print(json.dumps(json.loads((out/'summary.json').read_text())['counts']))
