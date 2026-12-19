#!/usr/bin/env python3
import statistics
from common import ROOT,H,thread_counts,run_heat,choose_repeat,write_csv,write_environment
K=100; GRIDS=[256,512,1024,2048]; h=H(); Ps=thread_counts(h)
write_environment()
print(f"H={h}; P={Ps}")
rows=[]
for G in GRIDS:
    # Same repeat for serial/basic/persistent at this workload; pilot uses H as conservative parallel representative.
    repeat=choose_repeat(G,G,K,['serial','basic-row','persistent-row'],h,target=0.1)
    configs=[('serial',1)] + [(v,n) for v in ['basic-row','persistent-row'] for n in Ps]
    for version,N in configs:
        print(f"Warm-up {version} G={G} N={N} repeat={repeat}")
        run_heat(version,G,G,K,N,repeat=repeat,no_reference=True)
        for run in range(1,4):
            d=run_heat(version,G,G,K,N,repeat=repeat,no_reference=False)
            rows.append(dict(version=version,rows=G,cols=G,K_requested=K,K_actual=d['K_actual'],N_requested=N,N_actual=d['N_actual'],schedule=d['schedule'],chunk='NA',tile='NA',threshold='NA',selected_path='NA',repeat=repeat,run=run,time_s=d['time_s'],MLUPS=d['MLUPS'],max_error=d['max_error'],ok=d['ok'],mode='fixed',status=d['status']))
fields=list(rows[0])
write_csv(ROOT/'results/scaling/raw.csv',rows,fields)
# summaries + serial baseline metrics
out=[]
for G in GRIDS:
    serial=[float(r['time_s']) for r in rows if int(r['rows'])==G and r['version']=='serial']
    Ts=statistics.median(serial)
    for version,N in [('serial',1)]+[(v,n) for v in ['basic-row','persistent-row'] for n in Ps]:
        rs=[r for r in rows if int(r['rows'])==G and r['version']==version and int(r['N_requested'])==N]
        ts=[float(r['time_s']) for r in rs]; tm=statistics.median(ts)
        speedup=1.0 if version=='serial' else Ts/tm
        eff=1.0 if version=='serial' else speedup/N
        ml=statistics.median(float(r['MLUPS']) for r in rs)
        out.append(dict(version=version,G=G,K=K,N=N,N_actual=rs[0]['N_actual'],repeat=rs[0]['repeat'],time_min_s=min(ts),time_median_s=tm,time_max_s=max(ts),speedup=speedup,efficiency=eff,MLUPS_median=ml))
write_csv(ROOT/'results/scaling/summary.csv',out,list(out[0]))
print(f"Wrote scaling results: {len(rows)} raw runs, {len(out)} summary rows")
