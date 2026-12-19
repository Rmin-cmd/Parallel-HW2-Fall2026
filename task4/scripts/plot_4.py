#!/usr/bin/env python3
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
SUMMARY=ROOT/'results/convergence/summary.csv'
TRACE=ROOT/'results/diagnostic/residual_history.csv'
PLOTS=ROOT/'plots'
PLOTS.mkdir(parents=True,exist_ok=True)

def read(path):
    with path.open(newline='') as f: return list(csv.DictReader(f))

def label(d):
    if d['version']=='serial-conv': return 'serial'
    base='critical' if d['version']=='critical-conv' else 'reduction'
    return f"{base} N={d['N_actual']}"

def plot_time(rows,g):
    subset=[d for d in rows if int(d['G'])==g and int(d['valid'])==1]
    series=sorted({label(d) for d in subset})
    fig,ax=plt.subplots(figsize=(8,5))
    xs=[0,1]
    tols=[0.1,0.01]
    width=0.8/max(1,len(series))
    for si,s in enumerate(series):
        ys=[]; lo=[]; hi=[]
        for t in tols:
            d=next(x for x in subset if label(x)==s and abs(float(x['tol'])-t)<1e-15)
            med=float(d['median_s']); mn=float(d['min_s']); mx=float(d['max_s'])
            ys.append(med); lo.append(med-mn); hi.append(mx-med)
        pos=[x-0.4+width/2+si*width for x in xs]
        ax.bar(pos,ys,width=width,label=s)
        ax.errorbar(pos,ys,yerr=[lo,hi],fmt='none',capsize=3)
    ax.set_xticks(xs,['0.1','0.01']); ax.set_xlabel('Tolerance')
    ax.set_ylabel('Median convergence time (s)'); ax.set_title(f'Task 4 convergence time, G={g}')
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(PLOTS/f'time_G{g}.png',dpi=180); plt.close(fig)

def plot_speedup(rows,g):
    subset=[d for d in rows if int(d['G'])==g and d['version']!='serial-conv' and int(d['valid'])==1]
    fig,ax=plt.subplots(figsize=(8,5))
    for s in sorted({label(d) for d in subset}):
        a=sorted([d for d in subset if label(d)==s],key=lambda x:float(x['tol']),reverse=True)
        ax.plot([float(d['tol']) for d in a],[float(d['speedup']) for d in a],marker='o',label=s)
    ax.axhline(1.0,linestyle='--')
    ax.set_xscale('log'); ax.invert_xaxis(); ax.set_xlabel('Tolerance'); ax.set_ylabel('Speedup vs serial')
    ax.set_title(f'Task 4 convergence speedup, G={g}'); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(PLOTS/f'speedup_G{g}.png',dpi=180); plt.close(fig)

def tables(rows):
    fields=['G','tol','version','N_actual','K_actual','final_residual','converged','median_s','speedup','valid']
    with (PLOTS/'convergence_table.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader();
        for d in rows: w.writerow({k:d[k] for k in fields})

def plot_trace(rows):
    fig,ax=plt.subplots(figsize=(8,5))
    for v in ['serial-conv','critical-conv','reduction-conv']:
        a=[d for d in rows if d['version']==v]
        ax.plot([int(d['timestep']) for d in a],[float(d['residual']) for d in a],label=v.replace('-conv',''))
    ax.set_yscale('log'); ax.set_xlabel('Timestep'); ax.set_ylabel('Residual (log scale)')
    ax.set_title('Residual history, G=64, tol=0.01'); ax.legend()
    fig.tight_layout(); fig.savefig(PLOTS/'residual_history_G64_tol001.png',dpi=180); plt.close(fig)

def main():
    if not SUMMARY.exists(): raise SystemExit('Missing results/convergence/summary.csv; run make sweep first.')
    rows=read(SUMMARY)
    for g in (64,256): plot_time(rows,g); plot_speedup(rows,g)
    tables(rows)
    if TRACE.exists(): plot_trace(read(TRACE))
    else: print('Note: residual-history CSV missing; run make diagnostic for that plot.')
    print(f'Plots/tables written under {PLOTS}')

if __name__=='__main__': main()
