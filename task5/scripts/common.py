from __future__ import annotations
import csv, os, re, statistics, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
HEAT = ROOT / "heat"
ENV = os.environ.copy()
ENV.setdefault("OMP_DYNAMIC","FALSE")
ENV.setdefault("OMP_PROC_BIND","close")
ENV.setdefault("OMP_PLACES","cores")

def H():
    try: return len(os.sched_getaffinity(0))
    except AttributeError: return os.cpu_count() or 1

def thread_counts(h): return sorted(set(x for x in [1,2,4,8,h] if x <= h))

def parse_kv(text):
    out={}
    for line in text.splitlines():
        if '=' in line:
            k,v=line.split('=',1); out[k.strip()]=v.strip()
    return out

def run_heat(version,R,C,K,N,threshold=None,repeat=1,no_reference=False,dump=None):
    cmd=[str(HEAT),version,str(R),str(C),str(K),str(N)]
    if version=='adaptive': cmd.append(str(threshold))
    cmd += ['--repeat',str(repeat)]
    if no_reference: cmd.append('--no-reference')
    if dump: cmd += ['--dump',str(dump)]
    p=subprocess.run(cmd,cwd=ROOT,env=ENV,text=True,capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(cmd)}\nstdout:\n{p.stdout}\nstderr:\n{p.stderr}")
    d=parse_kv(p.stdout); d['_stderr']=p.stderr.strip(); return d

def choose_repeat(R,C,K,versions,N,threshold=None,target=0.1):
    # One pilot each, then use the same conservative repeat for directly compared versions.
    times=[]
    for v in versions:
        d=run_heat(v,R,C,K,N if v!='serial' else 1,threshold if v=='adaptive' else None,1,True)
        times.append(max(float(d['time_s']),1e-9))
    fastest=min(times)
    return max(1,min(100000,int(target/fastest + 0.999999)))

def write_csv(path,rows,fields):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def summarize(rows,keys,time_key='time_s'):
    groups={}
    for r in rows: groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
    out=[]
    for key,rs in groups.items():
        ts=[float(r[time_key]) for r in rs]
        base={k:v for k,v in zip(keys,key)}
        base.update(n_runs=len(ts),time_min_s=min(ts),time_median_s=statistics.median(ts),time_max_s=max(ts))
        out.append(base)
    return out


def write_environment():
    out=ROOT/'results/environment.txt'
    cmds=[
        ('affinity_count', ['python3','-c','import os; print(len(os.sched_getaffinity(0)))']),
        ('taskset', ['taskset','-pc',str(os.getpid())]),
        ('lscpu', ['lscpu']),
        ('lscpu_e', ['lscpu','-e']),
        ('gcc_version', ['gcc','--version']),
        ('nproc', ['nproc']),
    ]
    parts=[f"OMP_DYNAMIC={ENV.get('OMP_DYNAMIC')}\nOMP_PROC_BIND={ENV.get('OMP_PROC_BIND')}\nOMP_PLACES={ENV.get('OMP_PLACES')}\n"]
    for name,cmd in cmds:
        try:
            p=subprocess.run(cmd,text=True,capture_output=True,env=ENV)
            parts.append(f"\n## {name}\n$ {' '.join(cmd)}\n{p.stdout}{p.stderr}")
        except FileNotFoundError as e:
            parts.append(f"\n## {name}\nUNAVAILABLE: {e}\n")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(''.join(parts))
    return out
