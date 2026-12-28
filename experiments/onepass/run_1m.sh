#!/bin/bash
cd "$(dirname "$0")/../.."
G='[12,24,48,64,96,128,200,300,400]'; D='[[16,500],[16,1000],[16,2000],[16,5000]]'; F='[[16,500],[16,2000],[32,500],[32,1000],[32,2000],[32,5000],[32,10000]]'
run(){ .venv/bin/python experiments/onepass/onepass.py --n 1000000 --pause 30 --system $1 --configs "$2" --out experiments/results/onepass/1m-$1.json > logs/onepass-1m-$1.log 2>&1 || { echo FAILED $1; tail -5 logs/onepass-1m-$1.log; }; echo "$1 $(date +%T)"; }
run hnsw "[[8,40,$G],[12,40,$G],[12,80,$G],[16,80,$G],[16,200,$G]]"
run nnd '[[15,1.0,0.001,null],[20,1.0,0.001,null],[30,1.0,0.001,null],[40,1.0,0.001,null]]'
run graft "[[2,25,16,$G],[4,50,32,$G],[4,100,32,$G],[8,200,32,$G],[16,400,64,$G]]"
run misi "[[0.02,16,32,8,100,32,$D],[0.05,16,64,8,100,32,$D],[0.05,32,64,8,100,32,$F],[0.05,32,128,16,400,64,$F],[0.1,32,64,8,100,32,$F]]"
.venv/bin/python experiments/onepass/compare.py 1m
