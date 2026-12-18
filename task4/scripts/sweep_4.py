#!/usr/bin/env python3
import argparse
import csv
import math
import os
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
os.environ.update(OMP_DYNAMIC='FALSE', OMP_PROC_BIND='close', OMP_PLACES='cores')
H = len(os.sched_getaffinity(0))
GS = [64, 256]
TOLS = [0.1, 0.01]
VERSIONS = ['serial-conv', 'critical-conv', 'reduction-conv']
PAR_THREADS = sorted({n for n in (2, H) if 1 <= n <= H})
RAW_FIELDS = [
    'version','rows','cols','tol','K_requested','K_actual','N_requested','N_actual',
    'schedule','chunk','tile','repeat','run','time_s','MLUPS','final_residual',
    'converged','max_error','ok','mode','status'
]

def parse_output(text):
    d = {}
    for line in text.splitlines():
        if '=' in line:
            k,v=line.split('=',1); d[k]=v
    return d

def call(version, g, tol, n, repeat=1, no_reference=False, trace=None):
    cmd = ['./heat', version, str(g), str(g), str(tol), str(n), '--repeat', str(repeat)]
    if no_reference:
        cmd.append('--no-reference')
    if trace:
        cmd += ['--trace', str(trace)]
    q = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    d = parse_output(q.stdout)
    if q.returncode != 0 or d.get('status') != 'ok':
        raise RuntimeError(f'FAILED: {" ".join(cmd)}\n{q.stdout}\n{q.stderr}')
    return d

def write_csv(path, rows, fields):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

def record_environment():
    env = ROOT/'results/environment.txt'
    env.parent.mkdir(parents=True, exist_ok=True)
    affinity = sorted(os.sched_getaffinity(0))
    text = [
        f'H={H}', f'affinity={affinity}', 'OMP_DYNAMIC=FALSE',
        'OMP_PROC_BIND=close', 'OMP_PLACES=cores',
        '', '$ taskset -pc $$', subprocess.getoutput('taskset -pc $$'),
        '', '$ gcc --version', subprocess.getoutput('gcc --version'),
        '', '$ lscpu', subprocess.getoutput('lscpu')
    ]
    env.write_text('\n'.join(text)+'\n')

def required_configs():
    configs=[]
    for g in GS:
        for tol in TOLS:
            configs.append(('serial-conv', g, tol, 1))
            for v in ('critical-conv','reduction-conv'):
                for n in PAR_THREADS:
                    configs.append((v,g,tol,n))
    return configs

def choose_repeat(g, tol):
    times=[]
    warm_configs=[('serial-conv',1)]
    for v in ('critical-conv','reduction-conv'):
        warm_configs.extend((v,n) for n in PAR_THREADS)
    for v,n in warm_configs:
        d=call(v,g,tol,n,repeat=1,no_reference=True)
        t=float(d['time_s'])
        if t > 0:
            times.append(t)
    fastest=min(times) if times else 0.1
    return max(1, min(1000, math.ceil(0.1/fastest)))

def summarize(raw_rows):
    groups={}
    for d in raw_rows:
        key=(d['version'],int(d['rows']),float(d['tol']),int(d['N_actual']))
        groups.setdefault(key,[]).append(d)
    summary=[]
    for (v,g,tol,n),ds in sorted(groups.items()):
        valid=[d for d in ds if d['ok']=='1' and d['status']=='ok']
        ts=[float(d['time_s']) for d in valid]
        if len(ts) != 3:
            continue
        ks={int(d['K_actual']) for d in valid}; conv={int(d['converged']) for d in valid}
        residuals=[float(d['final_residual']) for d in valid]
        summary.append({
            'version':v,'G':g,'tol':tol,'N_actual':n,
            'median_s':statistics.median(ts),'min_s':min(ts),'max_s':max(ts),
            'K_actual':next(iter(ks)) if len(ks)==1 else 'MISMATCH',
            'final_residual':statistics.median(residuals),
            'converged':next(iter(conv)) if len(conv)==1 else 'MISMATCH',
            'repeat':int(valid[0]['repeat']),'speedup':'NA','valid':1
        })
    baseline={(d['G'],d['tol']):d for d in summary if d['version']=='serial-conv'}
    for d in summary:
        if d['version']=='serial-conv':
            d['speedup']=1.0
            continue
        b=baseline[(d['G'],d['tol'])]
        same_work=(d['K_actual']==b['K_actual'] and d['converged']==b['converged'])
        d['valid']=1 if same_work else 0
        d['speedup']=b['median_s']/d['median_s'] if same_work else 'NA'
    return summary

def benchmark():
    record_environment()
    configs=required_configs()
    print(f'H={H}; parallel thread counts={PAR_THREADS}; distinct required configurations={len(configs)}')
    rows=[]
    repeats={}
    for g in GS:
        for tol in TOLS:
            rep=choose_repeat(g,tol)
            repeats[(g,tol)]=rep
            print(f'G={g}, tol={tol}: batch repeat={rep}', flush=True)
            # warm-up (validated) for every configuration
            for v,gg,tt,n in [c for c in configs if c[1]==g and c[2]==tol]:
                call(v,gg,tt,n,repeat=1,no_reference=False)
            # measured runs
            for run_id in range(1,4):
                for v,gg,tt,n in [c for c in configs if c[1]==g and c[2]==tol]:
                    d=call(v,gg,tt,n,repeat=rep,no_reference=False)
                    row={k:d.get(k,'NA') for k in RAW_FIELDS}
                    row['run']=run_id
                    rows.append(row)
                    write_csv(ROOT/'results/convergence/raw.csv',rows,RAW_FIELDS)
                    print(v,gg,tt,n,'run',run_id,'time',d['time_s'],'K',d['K_actual'],flush=True)
    summary=summarize(rows)
    write_csv(ROOT/'results/convergence/summary.csv',summary,list(summary[0].keys()))
    print('Wrote results/convergence/raw.csv and summary.csv')

def diagnostic():
    out = ROOT/'results/diagnostic/residual_history.csv'
    out.parent.mkdir(parents=True,exist_ok=True)
    all_rows=[]
    for v,n in [('serial-conv',1),('critical-conv',H),('reduction-conv',H)]:
        tmp=ROOT/'results/diagnostic'/f'.{v}.csv'
        d=call(v,64,0.01,n,repeat=1,no_reference=False,trace=tmp)
        with tmp.open(newline='') as f:
            all_rows.extend(csv.DictReader(f))
        tmp.unlink(missing_ok=True)
        print(v,'K=',d['K_actual'],'residual=',d['final_residual'])
    fields=['version','rows','cols','tol','N_actual','timestep','residual']
    write_csv(out,all_rows,fields)
    print(f'Wrote {out}')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--diagnostic-only',action='store_true')
    args=p.parse_args()
    if args.diagnostic_only:
        record_environment(); diagnostic()
    else:
        benchmark(); diagnostic()

if __name__=='__main__':
    main()
