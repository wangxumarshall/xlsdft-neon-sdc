from pathlib import Path
import csv, re, subprocess, statistics, sys
root=Path(__file__).resolve().parent.parent
case=root/'benchmark/si32'
baseline=root.parent/'build-nosve/xlsdft'
def run(label,program,threads,prefix='Si'):
    log=case/(label+'.log')
    with log.open('w') as f:
        subprocess.run([str(root/'run-neon'),'--program',str(program),'--threads',str(threads),prefix],cwd=case,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=300)
    s=log.read_text()
    time,unit=re.search(r'SCF total 3 loops took ([\d.]+) \[(ms|s)\]',s).groups()
    sec=float(time)*(0.001 if unit=='ms' else 1.)
    energy=float(re.findall(r'^Etot\s*=\s*([-\d.]+)',s,re.M)[-1])
    print(label, 'threads='+str(threads),'SCF='+str(round(sec,3))+'s',energy,flush=True)
    with (case/'times.tsv').open('a') as f: csv.writer(f,delimiter='\t').writerow([label,threads,sec,energy])
    return sec
if __name__=='__main__':
    (case/'times.tsv').write_text('run\tthreads_per_rank\tscf_seconds\tenergy\n')
    sweep={t:run('sweep-'+str(t),root/'xlsdft',t) for t in (4,8,16,'all')}
    best=min(sweep,key=sweep.get)
    b=[];n=[]
    for i in range(3):
        order=[('baseline',baseline,b),('neon',root/'xlsdft',n)]
        for name,program,times in order[::1 if i%2==0 else -1]:
            times.append(run(f'{name}-{i+1}',program,best))
    print('winner threads/rank',best,'baseline median',statistics.median(b),'neon median',statistics.median(n),'speedup',statistics.median(b)/statistics.median(n))
