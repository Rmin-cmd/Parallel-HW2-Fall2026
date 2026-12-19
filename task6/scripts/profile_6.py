#!/usr/bin/env python3
import subprocess
from common import ROOT,H,ENV,thread_counts
h=H(); outdir=ROOT/'results/profiling'; inpdir=ROOT/'results/inputs'; outdir.mkdir(parents=True,exist_ok=True); inpdir.mkdir(parents=True,exist_ok=True)
inp=inpdir/'G2048.bin'
prep=[str(ROOT/'heat'),'prepare-input','2048','2048',str(inp)]
subprocess.run(prep,cwd=ROOT,env=ENV,check=True,text=True)
configs=[('sequential',1),('data-parallel',3),('data-parallel',h),('functional-parallel',3),('functional-parallel',h)]
seen=set(); configs=[x for x in configs if not (x in seen or seen.add(x))]
events=['task-clock','context-switches','cycles','instructions','cache-misses','L1-dcache-load-misses']
# Repeat enough diagnostic operations so process startup/file load are minor relative to measured work.
repeat=100
for version,n in configs:
    tag=f'{version}_N{n}'; out=outdir/f'perf_{tag}.txt'
    cmd=['perf','stat','-e',','.join(events),str(ROOT/'heat'),'profile-file',version,str(n),str(inp),'--repeat',str(repeat)]
    print(' '.join(cmd)); p=subprocess.run(cmd,cwd=ROOT,env=ENV,text=True,capture_output=True)
    out.write_text('COMMAND: '+' '.join(cmd)+'\n\nSTDOUT:\n'+p.stdout+'\nSTDERR:\n'+p.stderr)
    if p.returncode: print(f'WARNING: perf failed/unsupported; raw log preserved: {out}')
print('Profiling complete; raw perf logs are in results/profiling/.')
