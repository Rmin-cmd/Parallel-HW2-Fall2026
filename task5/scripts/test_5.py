#!/usr/bin/env python3
import csv, math, tempfile
from pathlib import Path
from common import ROOT, run_heat, write_csv

def read_grid(p):
    with open(p) as f: return [[float(x) for x in row] for row in csv.reader(f)]

def assert_close(a,b,tol=1e-10):
    assert len(a)==len(b) and all(len(x)==len(y) for x,y in zip(a,b))
    m=max(abs(x-y) for ra,rb in zip(a,b) for x,y in zip(ra,rb))
    assert m<=tol, m

def expected_grid(R,C,interior):
    g=[[0.0]*C for _ in range(R)]
    for j in range(1,C-1): g[0][j]=100.0
    for i,row in enumerate(interior,1):
        for j,v in enumerate(row,1): g[i][j]=v
    return g

def dump(version,R,C,K,N,threshold=None):
    p=ROOT/'results/correctness'/(f'_tmp_{version}_{R}_{C}_{K}_{N}.csv')
    d=run_heat(version,R,C,K,N,threshold,1,False,p)
    g=read_grid(p); p.unlink(missing_ok=True)
    return d,g

rows=[]
# Exact 3x3 K=1 and K=7.
for K in [1,7]:
    d,g=dump('serial',3,3,K,1)
    assert_close(g, expected_grid(3,3,[[25.0]]))
    rows.append(dict(test=f'3x3_K{K}',version='serial',rows=3,cols=3,K=K,N=1,max_error=0.0,ok=1))
# Exact 5x5.
exact={1:[[25,25,25],[0,0,0],[0,0,0]],2:[[31.25,37.5,31.25],[6.25,6.25,6.25],[0,0,0]]}
for K,inside in exact.items():
    d,g=dump('serial',5,5,K,1)
    assert_close(g,expected_grid(5,5,inside))
    rows.append(dict(test=f'5x5_K{K}',version='serial',rows=5,cols=5,K=K,N=1,max_error=0.0,ok=1))
# Cross-version tests, including odd K and rectangular sizes.
for R,C in [(5,7),(35,37)]:
  for K in [1,2,7]:
    for N in [1,2,4]:
      for v in ['basic-row','persistent-row']:
        d,_=dump(v,R,C,K,N)
        e=float(d['max_error']); assert e<=1e-10 and d['ok']=='1'
        rows.append(dict(test='cross',version=v,rows=R,cols=C,K=K,N=N,max_error=e,ok=1))
# Adaptive path tests use a test-only threshold, not the future frozen benchmark rule.
for G,thr in [(5,10),(35,10)]:
    d,_=dump('adaptive',G,G,7,4,thr)
    e=float(d['max_error']); assert e<=1e-10 and d['ok']=='1'
    expected='serial' if G<thr else 'parallel'; assert d['selected_path']==expected
    rows.append(dict(test='adaptive_path',version='adaptive',rows=G,cols=G,K=7,N=4,max_error=e,ok=1))
write_csv(ROOT/'results/correctness/task5.csv',rows,['test','version','rows','cols','K','N','max_error','ok'])
print(f"PASS: {len(rows)} Task 5 correctness checks")
