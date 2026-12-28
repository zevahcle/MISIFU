#!/bin/bash
cd "$(dirname "$0")/../.."
for d in sift glove; do .venv/bin/python -W ignore experiments/signature/estimate.py --data $d --out experiments/results/signature/estimate-$d-s1.json > logs/estimate-$d-s1.log 2>&1 || { echo FAILED $d; tail -5 logs/estimate-$d-s1.log; }
grep -E "weights|query |edge |done" logs/estimate-$d-s1.log; grep -oE '"(known_share_top1000|candidates|reach)[^,]*' experiments/results/signature/estimate-$d-s1.json; done
