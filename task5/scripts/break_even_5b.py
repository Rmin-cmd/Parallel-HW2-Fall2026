#!/usr/bin/env python3
import statistics
from common import ROOT,H,run_heat,choose_repeat,write_csv
K=100; GRIDS=[16,32,64,128,256,512,1024]; h=H(); rows=[]
print(f"H={h}. Training sizes only: {GRIDS}")
for G in GRIDS:
    repeat=choose_repeat(G,G,K,['serial','persistent-row'],h,target=0.1)
    for version,N in [('serial',1),('persistent-row',h)]:
        run_heat(version,G,G,K,N,repeat=repeat,no_reference=True)
        for run in range(1,4):
            d=run_heat(version,G,G,K,N,repeat=repeat,no_reference=False)
            rows.append(dict(version=version,rows=G,cols=G,K_requested=K,K_actual=d['K_actual'],N_requested=N,N_actual=d['N_actual'],schedule=d['schedule'],chunk='NA',tile='NA',threshold='NA',selected_path='NA',repeat=repeat,run=run,time_s=d['time_s'],MLUPS=d['MLUPS'],max_error=d['max_error'],ok=d['ok'],mode='fixed',status=d['status']))
write_csv(ROOT/'results/break_even/raw.csv',rows,list(rows[0]))
out=[]
for G in GRIDS:
    s=[float(r['time_s']) for r in rows if int(r['rows'])==G and r['version']=='serial']
    p=[float(r['time_s']) for r in rows if int(r['rows'])==G and r['version']=='persistent-row']
    sm,pm=statistics.median(s),statistics.median(p); sp=sm/pm
    out.append(dict(G=G,K=K,H=h,serial_min_s=min(s),serial_median_s=sm,serial_max_s=max(s),parallel_min_s=min(p),parallel_median_s=pm,parallel_max_s=max(p),speedup_H=sp,parallel_over_serial=pm/sm,winner='parallel' if pm<sm else 'serial'))
write_csv(ROOT/'results/break_even/summary.csv',out,list(out[0]))
print("Training sweep complete. DO NOT run Task 5c yet.")
print("Inspect results/break_even/summary.csv and freeze a threshold in results/break_even/frozen_rule.txt")
print("Format: threshold=NUMBER")
