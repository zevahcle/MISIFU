#!/bin/bash
cd "$(dirname "$0")/../.."
for d in names sift-js; do .venv/bin/python -W ignore experiments/signature/estimate_metric.py --data $d --out experiments/results/signature/estimate-metric-$d-s1.json > logs/estimate-metric-$d-s1.log 2>&1 || echo FAILED $d; grep -v "objects\|query " logs/estimate-metric-$d-s1.log; done
