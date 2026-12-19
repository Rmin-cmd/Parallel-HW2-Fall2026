#!/usr/bin/env python3
import csv
from pathlib import Path
import matplotlib.pyplot as plt
from common import ROOT
summ=ROOT/'results/functional/summary.csv'
if not summ.exists(): raise SystemExit('Missing summary.csv; run make sweep first.')
rows=list(csv.DictReader(summ.open()))
out=ROOT/'plots'; out.mkdir(exist_ok=True)
for G in [256,1024,2048]:
    rg=[r for r in rows if int(r['G'])==G]; seq=next(float(r['time_median_s']) for r in rg if r['version']=='sequential')
    for metric,ylabel in [('time_median_s','Median diagnostic time (s)'),('speedup','Speedup'),('efficiency','Efficiency')]:
        fig,ax=plt.subplots()
        for v,label in [('data-parallel','data-parallel'),('functional-parallel','functional-parallel')]:
            rv=sorted([r for r in rg if r['version']==v],key=lambda r:int(r['N_requested']))
            xs=[int(r['N_requested']) for r in rv]; ys=[float(r[metric]) for r in rv]
            ax.plot(xs,ys,marker='o',label=label)
        if metric=='time_median_s': ax.axhline(seq,linestyle='--',label='sequential baseline')
        if metric=='speedup': ax.axhline(1.0,linestyle='--',label='speedup = 1')
        ax.set_xlabel('Threads N'); ax.set_ylabel(ylabel); ax.set_title(f'Task 6 {ylabel} — G={G}'); ax.legend(); ax.grid(True,alpha=.25)
        fig.tight_layout(); fig.savefig(out/f'{metric}_G{G}.png',dpi=160); plt.close(fig)
inst=ROOT/'results/instrumentation/sections.csv'
if inst.exists():
    rr=[r for r in csv.DictReader(inst.open()) if int(r['N_requested'])==3]
    if rr:
        fig,ax=plt.subplots(); ax.bar([r['section'] for r in rr],[float(r['time_s']) for r in rr])
        for i,r in enumerate(rr): ax.text(i,float(r['time_s']),f"T{r['thread_id']}",ha='center',va='bottom')
        ax.set_ylabel('Section duration (s)'); ax.set_title('Functional section durations — G=2048, N=3'); fig.tight_layout(); fig.savefig(out/'section_durations_G2048_N3.png',dpi=160); plt.close(fig)
print('Plots regenerated from saved CSV files only.')
