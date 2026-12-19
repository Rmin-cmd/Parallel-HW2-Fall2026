#!/usr/bin/env python3
import statistics
from common import ROOT,H,thread_counts,run_heat,choose_repeat,write_csv,write_environment
h=H(); ns=thread_counts(h); write_environment(); raw=[]
for G in [256,1024,2048]:
    repeat=choose_repeat(G,ns)
    print(f'G={G}: H={h}, P6={ns}, repeat={repeat}')
    configs=[('sequential',1)]+[(v,n) for v in ['data-parallel','functional-parallel'] for n in ns]
    for version,n in configs:
        # program performs one untimed warm-up internally; collect exactly 3 measured invocations.
        for run in range(1,4):
            d=run_heat(version,G,G,n,repeat)
            if d['ok']!='1': raise RuntimeError(f'validation failed: {version}, G={G}, N={n}')
            raw.append(dict(version=version,G=G,N_requested='NA' if version=='sequential' else n,
                N_actual='NA' if version=='sequential' else d['N_actual'],repeat=repeat,run=run,
                time_s=float(d['time_s']),avg=float(d['avg']),max_temp=float(d['max_temp']),
                total_change=float(d['total_change']),max_error=float(d['max_error']),ok=int(d['ok']),status=d['status']))
fields=['version','G','N_requested','N_actual','repeat','run','time_s','avg','max_temp','total_change','max_error','ok','status']
write_csv(ROOT/'results/functional/functional.csv',raw,fields)
summary=[]
for G in [256,1024,2048]:
    base=[r['time_s'] for r in raw if r['G']==G and r['version']=='sequential']
    tbase=statistics.median(base)
    groups={}
    for r in raw:
        if r['G']!=G: continue
        key=(r['version'],r['N_requested'],r['N_actual'],r['repeat']); groups.setdefault(key,[]).append(r['time_s'])
    for (version,nreq,nact,repeat),ts in groups.items():
        med=statistics.median(ts); speed=tbase/med
        eff='NA' if version=='sequential' else speed/int(nreq)
        summary.append(dict(version=version,G=G,N_requested=nreq,N_actual=nact,repeat=repeat,n_runs=len(ts),
            time_min_s=min(ts),time_median_s=med,time_max_s=max(ts),speedup=speed,efficiency=eff))
write_csv(ROOT/'results/functional/summary.csv',summary,['version','G','N_requested','N_actual','repeat','n_runs','time_min_s','time_median_s','time_max_s','speedup','efficiency'])
print(f'Wrote {len(raw)} raw runs and {len(summary)} summaries. Distinct configs={len(summary)}')
