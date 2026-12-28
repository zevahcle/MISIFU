#!/bin/bash
# The 2020 local simplex re-ranking against our estimate: same lists, candidates, 64 stored points and queries.
cd "$(dirname "$0")/../.."
for d in sift-l2 sift-js names; do .venv/bin/python -W ignore experiments/signature/estimate_metric.py --data $d --rival 0 --local 1 --out experiments/results/signature/local-simplex-$d-s1.json > logs/local-simplex-$d-s1.log 2>&1 || echo FAILED $d; grep "held-out\|shared points\|sample search\|Error" logs/local-simplex-$d-s1.log; done
