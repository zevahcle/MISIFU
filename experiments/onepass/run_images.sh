#!/bin/bash
cd "$(dirname "$0")/../.."
r(){ .venv/bin/python experiments/onepass/images_onepass.py --n 100000 --ne 500 --system $1 --configs "$2" --out experiments/results/onepass/images-100k-$1.json > logs/images-100k-$1.log 2>&1 || { echo FAILED $1; tail -5 logs/images-100k-$1.log; }; echo "$1 $(date +%T)"; }
r piv '[[32,0.01,500,0.995],[64,0.01,500,0.995],[128,0.01,300,0.995]]'
r est '[[0.02,64,32,0.1,16,[0],500,0.995],[0.02,64,64,0.1,16,[0],500,0.995],[0.05,64,48,0.1,16,[0],500,0.995]]'
r hnsw '[[8,40,[12,48]],[12,40,[12,32,64]]]'
r nnd '[[10,1.0],[15,1.0]]'
.venv/bin/python - <<'P'
import json
A=[r for s in('piv','est','hnsw','nnd') for r in json.load(open(f'experiments/results/onepass/images-100k-{s}.json'))['rows']]
for t in(.9,.95,.98,.99):
    for s in('piv','est','hnsw','nnd'):
        B=[r for r in A if r['system']==s and r['recall']>=t]
        if B: b=min(B,key=lambda r:r['total_dist']); c=min(B,key=lambda r:r['total_s']); print(t,s,round(b['total_dist']),round(b['recall'],4),round(b['total_s']),'s | fastest',round(c['total_s']),'s',{k:b.get(k) for k in('P','alpha','ef','C','M','K') if k in b})
        else: print(t,s,'not reached')
P
