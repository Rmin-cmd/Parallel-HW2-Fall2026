#!/usr/bin/env python3
import os,subprocess
from pathlib import Path
from common import ROOT,H,ENV
h=H(); outdir=ROOT/'results/profiling'; outdir.mkdir(parents=True,exist_ok=True)
events=['task-clock','context-switches','cycles','instructions','cache-misses','L1-dcache-load-misses']
for G in [256,2048]:
    out=outdir/f'perf_persistent_G{G}_N{h}.txt'
    cmd=['perf','stat','-e',','.join(events),str(ROOT/'heat'),'persistent-row',str(G),str(G),'100',str(h),'--no-reference']
    print(' '.join(cmd))
    p=subprocess.run(cmd,cwd=ROOT,env=ENV,text=True,capture_output=True)
    out.write_text('COMMAND: '+' '.join(cmd)+'\n\nSTDOUT:\n'+p.stdout+'\nSTDERR:\n'+p.stderr)
    if p.returncode!=0:
        print(f'WARNING: perf failed/unsupported for G={G}; raw log preserved at {out}')
