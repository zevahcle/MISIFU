#!/bin/bash
# Repeat of the .95 result with frozen settings on other names, another sample and other evaluation objects
cd "$(dirname "$0")/../.."
R=experiments/results/onepass; P=.venv/bin/python; G='[12,24,32,48,64,96]'
$P experiments/onepass/onepass.py --n 1000000 --data-seed 11 --system nnd --configs '[[15,1.0,0.001,null],[20,1.0,0.001,null],[30,1.0,0.001,null]]' --out $R/confirm-nnd.json > logs/confirm-nnd.log 2>&1 || echo FAILED nnd
$P experiments/onepass/onepass.py --n 1000000 --data-seed 11 --system hnsw --configs "[[8,40,$G],[12,40,$G],[12,80,$G],[16,80,$G]]" --out $R/confirm-hnsw.json > logs/confirm-hnsw.log 2>&1 || echo FAILED hnsw
$P experiments/onepass/estimate_onepass.py --n 1000000 --data-seed 11 --seed 12 --Cmax 1000 --screen "[8]" --full "[8]" --configs '[[0.01,64,32,"visited+",16,200]]' --out $R/confirm-estimate.json > logs/confirm-estimate.log 2>&1 || { echo FAILED estimate; tail -5 logs/confirm-estimate.log; }
$P experiments/onepass/compare_estimate.py $R/confirm-estimate.json $R/confirm-nnd.json $R/confirm-hnsw.json
grep "'C': 500, 'both': 1" logs/confirm-estimate.log
