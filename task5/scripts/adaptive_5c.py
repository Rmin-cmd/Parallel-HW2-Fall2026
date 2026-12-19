#!/usr/bin/env python3
import re,statistics
from common import ROOT,H,run_heat,choose_repeat,write_csv
rule=ROOT/'results/break_even/frozen_rule.txt'
if not rule.exists(): raise SystemExit('ERROR: freeze threshold first: results/break_even/frozen_rule.txt')
m=re.search(r'threshold\s*=\s*(\d+)',rule.read_text(),re.I)
if not m: raise SystemExit('ERROR: frozen_rule.txt must contain threshold=NUMBER')
threshold=int(m.group(1)); K=100; GRIDS=[48,192,768]; h=H(); rows=[]
print(f"Frozen threshold={threshold}; H={h}; held-out sizes={GRIDS}")
for G in GRIDS:
    repeat=choose_repeat(G,G,K,['serial','persistent-row','adaptive'],h,threshold,target=0.1)
    configs=[('serial',1),('persistent-row',h),('adaptive',h)]
    for version,N in configs:
        run_heat(version,G,G,K,N,threshold if version=='adaptive' else None,repeat,True)
        for run in range(1,4):
            d=run_heat(version,G,G,K,N,threshold if version=='adaptive' else None,repeat,False)
            rows.append(dict(version=version,rows=G,cols=G,K_requested=K,K_actual=d['K_actual'],N_requested=N,N_actual=d['N_actual'],schedule=d['schedule'],chunk='NA',tile='NA',threshold=threshold if version=='adaptive' else 'NA',selected_path=d['selected_path'],repeat=repeat,run=run,time_s=d['time_s'],MLUPS=d['MLUPS'],max_error=d['max_error'],ok=d['ok'],mode='fixed',status=d['status']))
write_csv(ROOT/'results/adaptive/raw.csv',rows,list(rows[0]))
out=[]
for G in GRIDS:
    med={v:statistics.median(float(r['time_s']) for r in rows if int(r['rows'])==G and r['version']==v) for v in ['serial','persistent-row','adaptive']}
    ad=[r for r in rows if int(r['rows'])==G and r['version']=='adaptive'][0]['selected_path']
    best='serial' if med['serial']<med['persistent-row'] else 'parallel'
    out.append(dict(G=G,K=K,H=h,threshold=threshold,adaptive_selected_path=ad,serial_median_s=med['serial'],parallel_median_s=med['persistent-row'],adaptive_median_s=med['adaptive'],best_actual_version=best,adaptive_decision_correct=int(ad==best)))
write_csv(ROOT/'results/adaptive/summary.csv',out,list(out[0]))
print('Held-out evaluation complete. The frozen threshold must not be changed based on these results.')
