import csv, os, sys, subprocess, statistics, math, shutil
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
os.environ.update(OMP_DYNAMIC='FALSE', OMP_PROC_BIND='close', OMP_PLACES='cores')
H=len(os.sched_getaffinity(0))
FIELDS='version rows cols K_requested K_actual N_requested N_actual schedule chunk tile repeat run time_s MLUPS max_error ok mode status'.split()
def run(v,r,c,k,n,repeat=1):
    d=dict.fromkeys(FIELDS,'NA'); d.update(version=v,rows=r,cols=c,K_requested=k,N_requested=n,repeat=repeat)
    try:
        q=subprocess.run(['./heat',v,str(r),str(c),str(k),str(n),'--repeat',str(repeat)],capture_output=True,text=True,timeout=60)
        grid=[]
        for line in q.stdout.splitlines():
            if '=' not in line: continue
            key,val=line.split('=',1)
            if key=='grid': grid.append([float(x) for x in val.split(',')])
            elif key in d: d[key]=val
        if q.returncode: d['status']='failed'; print(q.stderr)
        return d,grid
    except subprocess.TimeoutExpired:
        d['status']='timeout'; return d,[]
def write(path,rows,fields):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
def test(part):
    versions={'3a':['repeated','persistent'],'3b':['persistent','nowait'],'all':['repeated','persistent','nowait']}[part]
    rows=[]
    for v in ['serial']+versions:
        for r,c in [(3,3),(5,5),(5,7),(35,37)]:
            for k in [0,1,2,7]:
                for n in ([1] if v=='serial' else [1,2,4]):
                    d,g=run(v,r,c,k,n); d['run']=1
                    expected=None
                    if (r,c)==(3,3): expected=[[0 if k==0 else 25]]
                    if (r,c,k)==(5,5,1): expected=[[25]*3,[0]*3,[0]*3]
                    if (r,c,k)==(5,5,2): expected=[[31.25,37.5,31.25],[6.25]*3,[0]*3]
                    if expected is not None and [x[1:-1] for x in g[1:-1]]!=expected: d.update(ok=0,status='failed')
                    rows.append(d)
    write(f'results/correctness/{"task3" if part=="all" else part}.csv',rows,FIELDS)
    if any(d['status']!='ok' for d in rows): raise SystemExit('Correctness FAILED')
    print(f'PASS: {len(rows)} tests')
def sweep(part):
    vs,gs,ns= (['repeated','persistent'],[32,128,1024],sorted({1,2,H})) if part=='3a' else (['persistent','nowait'],[32,1024],[H])
    folder=Path('results/task'+part); folder.mkdir(parents=True,exist_ok=True)
    (folder/'environment.txt').write_text(f'H={H}\naffinity={sorted(os.sched_getaffinity(0))}\nOMP_DYNAMIC=FALSE\nOMP_PROC_BIND=close\nOMP_PLACES=cores\n'+subprocess.getoutput('gcc --version; lscpu'))
    rows=[]; summary=[]
    for g in gs:
        for n in ns:
            warm={v:run(v,g,g,500,n)[0] for v in vs}
            valid=[float(d['time_s']) for d in warm.values() if d['status']=='ok']
            rep=min(1000,max(1,math.ceil(.1/min(valid)))) if len(valid)==2 and min(valid)>0 else 1
            for i in range(1,4):
                for v in vs:
                    d,_=run(v,g,g,500,n,rep); d['run']=i; rows.append(d); print(v,g,n,i,d['status'],d['time_s'],flush=True)
                    write(folder/'raw.csv',rows,FIELDS)
    summarize(part)
def summarize(part):
    folder=Path('results/task'+part); rows=list(csv.DictReader((folder/'raw.csv').open())); out=[]
    for g,n,v in sorted({(int(d['rows']),int(d['N_requested']),d['version']) for d in rows}):
        ds=[d for d in rows if (int(d['rows']),int(d['N_requested']),d['version'])==(g,n,v)]
        ts=[float(d['time_s']) for d in ds if d['status']=='ok' and d['ok']=='1']; good=len(ts)==3
        med=statistics.median(ts) if good else None
        out.append(dict(G=g,N=n,version=v,median_s=med,min_s=min(ts) if good else None,max_s=max(ts) if good else None,MLUPS=(g-2)**2*500/1e6/med if med else None,ratio=None,status='ok' if good else 'invalid'))
    for d in out:
        a,b=('repeated','persistent') if part=='3a' else ('persistent','nowait')
        pair={x['version']:x['median_s'] for x in out if (x['G'],x['N'])==(d['G'],d['N'])}
        if pair.get(a) and pair.get(b): d['ratio']=pair[a]/pair[b]
    write(folder/'summary.csv',out,list(out[0])); return out
def plots(part):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ds=summarize(part); folder=Path('plots/task'+part); folder.mkdir(parents=True,exist_ok=True)
    for n in sorted({d['N'] for d in ds}):
        for metric in ['median_s','MLUPS','ratio']:
            fig,ax=plt.subplots()
            for v in sorted({d['version'] for d in ds}):
                if metric=='ratio' and v!=sorted({d['version'] for d in ds})[0]: continue
                a=[d for d in ds if d['N']==n and d['version']==v and d[metric] is not None]
                x=[d['G'] for d in a]; y=[d[metric] for d in a]
                if metric=='median_s': ax.errorbar(x,y,yerr=[[d['median_s']-d['min_s'] for d in a],[d['max_s']-d['median_s'] for d in a]],marker='o',label=v)
                else: ax.plot(x,y,marker='o',label=v if metric!='ratio' else ('repeated/persistent' if part=='3a' else 'persistent/nowait'))
            ax.set_xscale('log',base=2); ax.set_xlabel('Grid size G'); ax.set_ylabel(metric); ax.set_title(f'Task {part}, N={n}'); ax.legend(); fig.tight_layout(); fig.savefig(folder/f'{metric}_N{n}.png',dpi=160); plt.close(fig)
def profile():
    p=Path('perf/task3a'); p.mkdir(parents=True,exist_ok=True)
    (p/'config.txt').write_text(f'G=32 K=500 N={H} repeat=1\nWhole process counters; no serial reference.\n')
    for v in ['repeated','persistent']:
        for event in ['task-clock','context-switches','cycles','instructions','cache-misses','L1-dcache-load-misses']:
            for i in range(1,4):
                stem=p/f'{v}_{event}_{i}'
                if not shutil.which('perf'): stem.with_suffix('.status').write_text('perf unavailable'); continue
                with stem.with_suffix('.stdout').open('w') as o, stem.with_suffix('.stderr').open('w') as e:
                    try:
                        q=subprocess.run(['perf','stat','-e',event,'-o',str(stem.with_suffix('.txt')),'--','./heat',v,'32','32','500',str(H),'--profile'],stdout=o,stderr=e,timeout=60); status=str(q.returncode)
                    except subprocess.TimeoutExpired: status='timeout'
                stem.with_suffix('.status').write_text(status+'\n')
if __name__=='__main__':
    action,part=sys.argv[1:]; {'test':lambda:test(part),'sweep':lambda:sweep(part),'plots':lambda:plots(part),'profile':profile}[action]()
