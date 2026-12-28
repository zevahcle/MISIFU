#!/bin/bash
# Global pivots (and the dimensions) on every 10^6 dataset, then our estimate on the two high-dimensional ones.
g(){ .venv/bin/python experiments/signature/global_pivots.py --data $1 --P "$2" --out experiments/results/signature/global-pivots-$1-$3.json > logs/global-pivots-$1-$3.log 2>&1 || echo FAILED pivots $1 $3; echo "== $1 $3 $(date +%H:%M)"; tail -5 logs/global-pivots-$1-$3.log; }
g sift-l2 '[32,64,128]' a; g glove-l2 '[64,128]' a; g gist-l2 '[128,256,512]' a; g msmarco-l2 '[128,256,512]' a
g sift-js '[32,64,128,256]' a; g names '[64,128,256]' a; g names '[512]' b; g gist-l2 '[1024]' b; g msmarco-l2 '[1024]' b
for d in gist-l2 msmarco-l2; do .venv/bin/python experiments/signature/estimate_metric.py --data $d --nq 400 --out experiments/results/signature/estimate-metric-$d-s1.json > logs/estimate-metric-$d-s1.log 2>&1 || echo FAILED estimate $d; echo "== estimate $d $(date +%H:%M)"; grep "held-out\|sample search\|hnsw" logs/estimate-metric-$d-s1.log | cut -c1-900; done
echo ALL DONE
