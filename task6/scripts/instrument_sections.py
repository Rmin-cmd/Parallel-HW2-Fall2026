#!/usr/bin/env python3
import subprocess
from common import ROOT,H,thread_counts,ENV,parse_kv,write_csv
h=H(); ns=thread_counts(h); rows=[]
for n in ns:
    cmd=[str(ROOT/'heat'),'instrument','2048','2048',str(n)]
    p=subprocess.run(cmd,cwd=ROOT,env=ENV,text=True,capture_output=True)
    if p.returncode: raise RuntimeError(p.stdout+'\n'+p.stderr)
    d=parse_kv(p.stdout)
    for section,prefix in [('average','average'),('maximum','maximum'),('total_change','total_change')]:
        rows.append(dict(G=2048,N_requested=n,N_actual=d['N_actual'],section=section,thread_id=d[prefix+'_thread'],time_s=d[prefix+'_time_s'],ok=d['ok']))
write_csv(ROOT/'results/instrumentation/sections.csv',rows,['G','N_requested','N_actual','section','thread_id','time_s','ok'])
print(f'Wrote {len(rows)} section records to results/instrumentation/sections.csv')
