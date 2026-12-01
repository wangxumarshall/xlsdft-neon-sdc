from bench import baseline,root,run
from statistics import median
samples=[[],[]]
for i in range(3):
    for j in ([0,1] if i%2==0 else [1,0]):
        name,program=[('generic',baseline),('neon',root/'xlsdft')][j]
        samples[j].append(run(f'101-{name}-{i+1}',program,'all'))
print('medians', *map(median,samples),'speedup',median(samples[0])/median(samples[1]))
