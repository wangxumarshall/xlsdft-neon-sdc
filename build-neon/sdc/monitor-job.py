#!/usr/bin/env python3
import argparse,csv,json,os,subprocess,time,statistics
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('prefix');p.add_argument('--threads',default='all');p.add_argument('--program',type=Path);a=p.parse_args()
root=Path(__file__).resolve().parents[1]; directory=a.directory.resolve()
exe=(a.program or root/'xlsdft').resolve()
def cpus():
    out={}
    for row in Path('/proc/stat').read_text().splitlines():
        fields=row.split()
        if fields and fields[0][3:].isdigit() and fields[0].startswith('cpu'):
            v=list(map(int,fields[1:9]));out[int(fields[0][3:])]=(sum(v),v[3]+v[4])
    return out
def ticks():
    vals={}
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            base=path.parent
            if (base/'comm').read_text().strip()!=exe.name[:15] or (base/'cwd').resolve()!=directory:continue
            for thread in (base/'task').iterdir():
                f=(thread/'stat').read_text().rsplit(')',1)[1].split()
                vals[int(thread.name)]=(int(f[11])+int(f[12]),int(f[36]))
        except (OSError,IndexError,ValueError):continue
    return vals
def edac():
    return {str(x):x.read_text().strip() for x in Path('/sys/devices/system/edac/mc').glob('mc[0-9]*/*_count') if x.name in ('ce_count','ue_count')}
def freq(c):
    p=Path(f'/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq')
    return p.read_text().strip() if p.is_file() else ''
before=edac(); hz=os.sysconf('SC_CLK_TCK'); initial=cpus(); prev=initial; last=time.monotonic(); prev_threads={}
usage=[]; app=[]; active_counts=[]; active_cores=set(); cpulist=sorted(initial)
cmd=[str(root/'run-neon'),'--threads',a.threads,'--program',str(exe),a.prefix]
with (directory/'run.log').open('w') as log,(directory/'utilization.csv').open('w') as out:
    proc=subprocess.Popen(cmd,cwd=directory,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
    w=csv.writer(out);w.writerow(['unix','app_core_equivalents','app_cpus_active','cpu122_khz','cpu123_khz']+[f'cpu{x}_host_busy_pct' for x in cpulist])
    while proc.poll() is None:
        time.sleep(1)
        current=cpus();tasks=ticks();now=time.monotonic()
        pairs=[(max(0,t-prev_threads[tid][0]),cpu) for tid,(t,cpu) in tasks.items() if tid in prev_threads]
        busy={cpu for t,cpu in pairs if t>0};active_cores.update(busy)
        cores=sum(t for t,cpu in pairs)/hz/(now-last); frac=[]
        for cpu in cpulist:
            total,idle=current.get(cpu,prev[cpu]);t0,i0=prev[cpu];frac.append(round(100*(1-(idle-i0)/max(1,total-t0)),2))
        if pairs:app.append(cores);active_counts.append(len(busy));usage.append(frac)
        w.writerow([time.time(),round(cores,2),len(busy),freq(122),freq(123),*frac]);out.flush()
        prev=current;prev_threads=tasks;last=now
rc=proc.wait(); summary=dict(returncode=rc,online=cpulist,application_cpus_observed=sorted(active_cores),
    samples=len(app),peak_app_core_equivalents=max(app,default=0),median_app_core_equivalents=statistics.median(app) if app else 0,
    peak_simultaneous_cores=max(active_counts,default=0),samples_every_online_cpu_active=sum(x==len(cpulist) for x in active_counts),
    per_cpu_mean_host_busy={str(c):round(statistics.mean(v[i] for v in usage),2) for i,c in enumerate(cpulist)} if usage else {},
    edac_before=before,edac_after=edac())
(directory/'utilization.json').write_text(json.dumps(summary,indent=2));print('rc',rc,'peak',summary['peak_app_core_equivalents'],'seen',len(active_cores),'samples',len(app));raise SystemExit(rc)
