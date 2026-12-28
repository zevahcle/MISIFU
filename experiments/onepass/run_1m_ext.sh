#!/bin/bash
# Longer queries on cheap builds, all systems; merged with 1m-* into 1mx-*
cd "$(dirname "$0")/../.."
R=experiments/results/onepass; G='[200,300,400,600,800,1200]'; F='[[32,5000],[32,10000],[32,20000],[64,5000],[64,10000],[64,20000]]'
run(){ .venv/bin/python experiments/onepass/onepass.py --n 1000000 --pause 30 --system $1 --configs "$2" --out $R/1mext-$1.json > logs/onepass-1mext-$1.log 2>&1 || { echo FAILED $1; tail -5 logs/onepass-1mext-$1.log; }; echo "$1 $(date +%T)"; }
run graft "[[2,25,16,$G],[2,50,32,$G],[4,50,32,$G]]"
run hnsw "[[8,20,$G],[8,40,$G],[12,40,$G]]"
run misi "[[0.02,32,64,8,100,32,$F],[0.05,32,64,8,100,32,$F]]"
.venv/bin/python - <<'P'
import json,shutil
R='experiments/results/onepass/'
for s in('misi','graft','hnsw'):
    a=json.load(open(f'{R}1m-{s}.json')); a['rows']+=json.load(open(f'{R}1mext-{s}.json'))['rows']; json.dump(a,open(f'{R}1mx-{s}.json','w'))
shutil.copy(R+'1m-nnd.json',R+'1mx-nnd.json')
for r in json.load(open(R+'1mext-misi.json'))['rows']: print({k:r[k] for k in('alpha','k_s','C','build_dist','build_s','recall','out_recall','out_dist','out_qps')})
P
.venv/bin/python experiments/onepass/compare.py 1mx
