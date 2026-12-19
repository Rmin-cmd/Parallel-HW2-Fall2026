#!/usr/bin/env python3
import csv
from pathlib import Path
import matplotlib.pyplot as plt
from common import ROOT

def read(path):
    with open(path,newline='') as f:return list(csv.DictReader(f))
plots=ROOT/'plots'; plots.mkdir(exist_ok=True)
sc=ROOT/'results/scaling/summary.csv'
if sc.exists():
    rows=read(sc)
    for metric,ylabel,name in [('speedup','Speedup S(N)','speedup'),('efficiency','Efficiency E(N)','efficiency'),('MLUPS_median','MLUPS','mlups')]:
        for G in [256,512,1024,2048]:
            fig,ax=plt.subplots()
            for v in ['basic-row','persistent-row']:
                rs=sorted([r for r in rows if int(r['G'])==G and r['version']==v],key=lambda r:int(r['N']))
                ax.plot([int(r['N']) for r in rs],[float(r[metric]) for r in rs],marker='o',label=v)
            if metric=='speedup': ax.axhline(1.0,linestyle='--')
            ax.set_xlabel('Threads N'); ax.set_ylabel(ylabel); ax.set_title(f'Task 5a {ylabel}, G={G}, K=100'); ax.legend(); ax.grid(True,alpha=.3); fig.tight_layout(); fig.savefig(plots/f'{name}_G{G}.png',dpi=160); plt.close(fig)
be=ROOT/'results/break_even/summary.csv'
if be.exists():
    rows=read(be); G=[int(r['G']) for r in rows]
    fig,ax=plt.subplots(); ax.plot(G,[float(r['serial_median_s']) for r in rows],marker='o',label='serial'); ax.plot(G,[float(r['parallel_median_s']) for r in rows],marker='o',label='persistent H'); ax.set_xlabel('G'); ax.set_ylabel('Median time (s)'); ax.set_yscale('log'); ax.set_title('Task 5b break-even, K=100'); ax.legend(); ax.grid(True,alpha=.3); fig.tight_layout(); fig.savefig(plots/'break_even_time.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(); ax.plot(G,[float(r['speedup_H']) for r in rows],marker='o'); ax.axhline(1.0,linestyle='--'); ax.set_xlabel('G'); ax.set_ylabel('Speedup at H'); ax.set_title('Task 5b speedup vs grid size'); ax.grid(True,alpha=.3); fig.tight_layout(); fig.savefig(plots/'break_even_speedup.png',dpi=160); plt.close(fig)
ad=ROOT/'results/adaptive/summary.csv'
if ad.exists():
    rows=read(ad); G=[int(r['G']) for r in rows]; x=range(len(G)); w=.25
    fig,ax=plt.subplots(); ax.bar([i-w for i in x],[float(r['serial_median_s']) for r in rows],width=w,label='serial'); ax.bar(list(x),[float(r['parallel_median_s']) for r in rows],width=w,label='parallel H'); ax.bar([i+w for i in x],[float(r['adaptive_median_s']) for r in rows],width=w,label='adaptive'); ax.set_xticks(list(x),[str(g) for g in G]); ax.set_xlabel('G'); ax.set_ylabel('Median time (s)'); ax.set_title('Task 5c held-out adaptive evaluation'); ax.legend(); fig.tight_layout(); fig.savefig(plots/'adaptive_time.png',dpi=160); plt.close(fig)
print('Plots regenerated from existing CSV files only.')
